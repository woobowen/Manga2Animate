"""Automatic visual review with ecnu-max: segment QA, seam QA and pairwise film comparison.

Design rules (see docs/实验B执行方案 §3):
- The judge sees the source manga, the storyboard panels of the unit, the facts to
  check, the allowed variations and real-timestamped frames.  It never sees the
  method name, price, generation order or other candidates' scores.
- Every verdict must cite frame times.  UNKNOWN is allowed and expected when frames
  are too sparse or the view is blocked.
- Calls are cached by a key that covers the model, prompt version and the hashes of
  every image, so a replay never pays twice and a changed input never hits a stale
  answer.  Each real call is appended to a review-call log with usage and latency.

q / e scores: mean of the applicable items (1 / 0.5 / 0); UNKNOWN and NA are left
out and counted.  A required fact that FAILs marks the candidate `fact_fail`.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import ecnu_llm

PROMPT_VERSION = "J1-2026-12-13"  # J2 = J1 + STRICT_RULES; J3 = J2 + DETAIL_RULES; J4 = observe-then-compare (R06.3); L1 = local window re-review; SPEC = text-only spec check
STATUSES = ("PASS", "PARTIAL", "FAIL", "UNKNOWN", "NA")
ITEM_VALUES = (1, 0.5, 0, "UNKNOWN", "NA")
SEGMENT_ITEMS = ("人物与画风", "动作完成", "画面完整性")
SEAM_ITEMS = ("人物及服饰延续", "动作和物品状态", "空间与转场逻辑")
PAIR_DIMS = ("剧情忠实", "整片连贯", "动作与观感")

SEGMENT_TASK = """你是漫画改编视频的画面审核员。输入包括：原漫画页、本段对应的分镜格、必须核对的事实、允许的变化，以及按真实时间排列的视频帧（每帧前标有帧号和时间）。

要求：
1. 逐条核对“必须核对的事实”，给出 PASS、PARTIAL、FAIL、UNKNOWN 或 NA，并列出证据帧时间（秒）和一句可见证据。
2. 剧情要求只用于定义问题；判断视频里实际发生了什么时，只能引用视频帧，不能引用漫画或分镜。
3. 镜头遮挡、抽帧间隔可能漏掉动作时，用 UNKNOWN，不要猜测。对动作分别检查起始、过程、结果。
4. 另外评三项，每项给 1、0.5、0 或 UNKNOWN：人物与画风（人物身份、发型服饰、画风与角色设定是否一致）、动作完成（本段应有的动作是否完整发生）、画面完整性（有无肢体/面部崩坏、物体凭空出现消失、画面出现文字或字幕）。1=符合，0.5=局部问题，0=明显错误。
5. “观察项”只需记录看到了什么，不影响通过与否。
6. 只返回一个 JSON 对象，不要输出其他文字。"""

STRICT_RULES = """
补充规则（J2）：
A. 只有当某一帧清楚显示与事实相矛盾的状态时，才能判 FAIL，并必须给出这一帧的时间；没有看到某个动作或物体，不等于它没有发生。
B. 若关键时刻可能落在两帧之间（例如动作很快、物体被遮挡、帧间隔较大），判 UNKNOWN，并在 reason 中说明需要哪一段时间的加密帧。
C. 事实中的位置描述（如“脸旁”）按画面中的大致关系判断，不要求精确距离。"""

DETAIL_RULES = """
补充检查（J3，画面完整性一项）：逐帧对照前后帧，专门找以下问题，发现任何一项就不能给 1，并写出帧时间：
a. 道具数量或材质突然变化：同一人物手中、腰间或背后多出一件道具（例如出现第二把刀、木刀变成金属刀），或道具凭空出现、消失；
b. 人物脸上或身上出现不属于角色设定的色块、标记、多余线条；
c. 物体无支撑地悬浮、穿过身体，或肢体数量、手指明显异常；
d. 画面中出现文字、字幕或对话框。"""

SEAM_DETAIL = """
补充检查（S2）：对照两侧逐项比对，发现任何一项可察觉的不一致，对应项不能给 1：
a. 道具：数量、材质、持有人、位置是否一致（例如前段木刀、后段金属刀；前段一把、后段两把）；
b. 人物：发型、服饰、脸部标记、体型是否一致；
c. 方向与空间：人物朝向、左右位置、背景地点的变化是否能由切镜类型解释。"""

OBSERVE_TASK = """你是视频画面记录员。下面只有按真实时间排列的视频帧，没有任何剧情说明。请客观记录看到的内容，不要推测剧情。

要求：
1. 按镜头分组（写出每个镜头的起止时间）。每个镜头列出：出现的人物（发型、服装、表情、动作）；每个人物手中、腰间、背后的道具（数量、材质如木或金属、颜色）；场景；画面里的文字。
2. 单独列出“异常”：某些帧里出现又消失的物体，道具数量或材质突然变化，脸上或身上的色块、标记、多余线条，肢体或手指异常，物体悬浮或穿过身体，画面闪烁或撕裂，动作倒放或重复。每条写起止时间、位置（左上、上中、右上、左中、中心、右中、左下、下中、右下）、看到的证据和把握程度。
3. 看不清就写“不确定”，不要猜。没有异常就返回空列表。
4. 只返回一个 JSON 对象，不要输出其他文字。"""

OBSERVE_FORMAT = {
    "shots": [{"t0": 0.0, "t1": 0.0, "people": ["<人物：发型、服装、表情、动作>"], "props": ["<道具：持有人、数量、材质、颜色>"],
               "scene": "<...>", "text": "<画面文字或无>"}],
    "anomalies": [{"t0": 0.0, "t1": 0.0, "region": "左上|上中|右上|左中|中心|右中|左下|下中|右下", "what": "<证据>",
                   "confidence": "高|中|低"}],
}

COMPARE_RULES = """
补充规则（J4，先看后比）：
A. 下面附有一份“只看视频、未看剧情”的观察记录。判断视频里实际发生了什么，以视频帧和这份记录为准；漫画和分镜只说明应该发生什么，不能当作视频内容的证据。
B. 观察记录和你看到的帧不一致时，回到对应时间的帧重新确认，在 reason 中说明以哪一帧为准。
C. 观察记录中的异常如果在帧里得到确认，画面完整性不能给 1；在 defects 中写出起止时间、位置、证据和严重程度。合法的镜头切换、反打、景别变化、表情变化、逆光和运动模糊不算异常。
D. 只有帧里清楚显示与事实矛盾时才判 FAIL，并写出帧时间；看不清时判 UNKNOWN。"""

DEFECT_FORMAT = {"defects": [{"t0": 0.0, "t1": 0.0, "region": "<位置>", "evidence": "<可见证据>", "severity": "轻|中|重",
                              "uncertain": "<不确定的原因或空>"}]}

LOCAL_TASK = """你是视频画面复核员。自动检测把下面这段视频里的一个短时间窗口标为“可能有问题”，并框出了一个区域。自动标记常常是误报（例如正常的镜头切换、表情变化、反打或运动模糊），请独立判断。

步骤：
1. 先只看视频帧：逐帧描述框内区域里有什么、前后帧之间发生了什么变化（出现、消失、变形、变色、数量或材质变化）。
2. 再看本段分镜格，判断这个变化是生成错误还是合法变化。生成错误包括：物体凭空出现或消失，道具数量或材质突变，脸上或身上出现不属于角色设定的色块或标记，肢体或手指异常，物体悬浮或穿过身体，画面闪烁、撕裂或倒放。
3. 给出结论 DEFECT（确认是错误）、LEGAL（合法变化或没有问题）或 UNSURE（看不清），并写出证据帧时间和位置。
4. 只返回一个 JSON 对象，不要输出其他文字。"""

LOCAL_TASK_V2 = """你是视频画面复核员。自动检测发现下面这段视频的一个区域在对应分镜格里找不到相似内容，并框出了这个区域。这样的区域常常是合法差异（换了机位或景别、表情变化、背景细节不同），请独立判断。

步骤：
1. 先只看视频帧：描述框内有什么物体或人物部位，逐个写出数量、材质或颜色、归属（谁拿着、在哪里），以及前后帧之间的变化（出现、消失、变形、变色）。
2. 再看本段分镜格，逐项比较框内内容与分镜中对应的内容：
   - 持续存在的矛盾：多出分镜和剧情里没有的物体或道具，道具数量或材质不同（例如分镜是一把木刀、视频是金属刀或两把刀），人物脸上或身上有不属于角色设定的色块或标记；
   - 短时错误：物体凭空出现或消失、闪烁、撕裂、肢体异常；
   - 合法差异：机位、景别、构图、背景细节、表情、运动模糊。
3. 给出结论 DEFECT（确认是错误，含持续矛盾或短时错误）、LEGAL（合法差异或没有问题）或 UNSURE（看不清），写出类型（持续矛盾、短时错误、合法差异）、证据帧时间、位置和可见证据。
4. 只返回一个 JSON 对象，不要输出其他文字。"""

LOCAL_FORMAT = {"observed": [{"t": 0.0, "content": "<框内看到的内容与变化>"}],
                "verdict": "DEFECT|LEGAL|UNSURE", "type": "持续矛盾|短时错误|合法差异", "t0": 0.0, "t1": 0.0, "region": "<位置>", "evidence": "<可见证据>",
                "reason": "<为什么是错误或合法变化>"}

SPEC_TASK = """你是规格核对员。你不看视频，只比较两份文字：
(1) 剧本对这一段画面的明确规格（原文英文句子，例如某物体的数量、材质、人数）；
(2) 另一位记录员只看视频、不知道规格时写下的观察记录。

要求：
1. 把规格拆成条目（物体或人物、数量、材质或关键属性）。
2. 对每一条判断：CONTRADICT（观察记录明确写出与规格不符的数量或材质，例如规格是木刀而记录写金属刀，规格一把而记录写两把）、CONSISTENT（记录写出的内容与规格相符）、NOT_OBSERVED（记录没有提到或说不确定）。
3. CONTRADICT 必须逐字引用观察记录中的原话和时间，不能推测；记录含糊时判 NOT_OBSERVED。
4. 只返回一个 JSON 对象，不要输出其他文字。"""

SPEC_FORMAT = {"items": [{"spec": "<规格条目>", "status": "CONTRADICT|CONSISTENT|NOT_OBSERVED", "quote": "<观察记录原话>",
                          "t0": 0.0, "t1": 0.0}]}

SEAM_TASK = """你是漫画改编视频的剪辑审核员。下面两组帧依次是“前段结尾”和“后段开头”，两段将被直接拼接。输入还包括原漫画页、两段对应的分镜格、切镜类型和允许的变化。

要求：
1. 先分别列出两侧可见的人物（含发型、服饰）、物品及其归属和状态、场景。
2. 再依据给定的切镜类型判断能否接上，评三项，每项给 1、0.5、0、UNKNOWN 或 NA：人物及服饰延续、动作和物品状态、空间与转场逻辑。1=自然衔接，0.5=有可察觉但不严重的问题，0=明显矛盾或跳变。
3. 正常反打允许左右方向变化，换景时背景可以变化；不要因为允许的变化扣分。
4. 每项给出两侧的证据时间和冲突原因。只引用视频帧作为证据。
5. 只返回一个 JSON 对象，不要输出其他文字。"""

PAIR_TASK = """你是漫画改编动画的评审。依据同一份原漫画页和关键事实表，比较两段匿名完整视频 X 和 Y（各自按真实时间抽帧）。

要求：
1. 先分别列出 X、Y 的遗漏、与漫画冲突之处、短动作是否完成，并给出时间。
2. 再分别对“剧情忠实”“整片连贯”“动作与观感”给出 X、Y、平 或 无法判断。
3. 最后给出整体偏好（X、Y、平 或 无法判断）和决定性时间点。证据不足的维度写“无法判断”。
4. 只返回一个 JSON 对象，不要输出其他文字。"""

SEGMENT_FORMAT = {
    "id": "<单元编号>",
    "facts": [{"id": "<事实编号>", "status": "PASS|PARTIAL|FAIL|UNKNOWN|NA", "evidence": [0.0], "reason": "<一句可见证据>"}],
    "items": [{"name": "人物与画风|动作完成|画面完整性", "score": "1|0.5|0|UNKNOWN", "evidence": [0.0], "reason": "<...>"}],
    "observations": [{"id": "<观察项编号>", "seen": "<看到了什么>", "evidence": [0.0]}],
    "review_needed": False,
}
SEAM_FORMAT = {
    "id": "<接缝编号>",
    "before": {"people": "<...>", "objects": "<...>", "scene": "<...>"},
    "after": {"people": "<...>", "objects": "<...>", "scene": "<...>"},
    "items": [{"name": "人物及服饰延续|动作和物品状态|空间与转场逻辑", "score": "1|0.5|0|UNKNOWN|NA",
               "evidence_before": [0.0], "evidence_after": [0.0], "reason": "<...>"}],
    "review_needed": False,
}
PAIR_FORMAT = {
    "X": {"missing": ["<...>"], "conflicts": ["<...>"], "actions": ["<...>"]},
    "Y": {"missing": ["<...>"], "conflicts": ["<...>"], "actions": ["<...>"]},
    "dims": {"剧情忠实": "X|Y|平|无法判断", "整片连贯": "X|Y|平|无法判断", "动作与观感": "X|Y|平|无法判断"},
    "overall": "X|Y|平|无法判断",
    "decisive_times": {"X": [0.0], "Y": [0.0]},
    "reason": "<...>",
}


def file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _image(path) -> dict:
    return ecnu_llm.image_part(path)


def _frames_parts(frames, prefix="F"):
    parts = []
    for k, fr in enumerate(frames, 1):
        parts.append({"type": "text", "text": f"[{prefix}{k:02d} t={fr['t']:.2f}s]"})
        parts.append(_image(fr["file"]))
    return parts


# ---------------------------------------------------------------- message builders

def segment_messages(unit_id, segment, manga_files, panel_file, frames, variant="J1") -> list:
    facts = [{"id": f["id"], "question": f["question"]} for f in segment["required"]]
    probes = [{"id": f"{unit_id}-probe", "question": segment["probe"]}] if segment.get("probe") else []
    task = SEGMENT_TASK + (STRICT_RULES if variant in ("J2", "J3") else "") + (DETAIL_RULES if variant == "J3" else "")
    head = (f"{task}\n\n单元编号：{unit_id}\n剧情节拍：{segment['beat']}\n"
            f"必须核对的事实：{json.dumps(facts, ensure_ascii=False)}\n"
            f"观察项：{json.dumps(probes, ensure_ascii=False)}\n"
            f"允许的变化：{segment.get('allow', '镜头角度、景别和背景细节可以与分镜不同；不要求逐格复刻。')}\n"
            f"返回格式示意：{json.dumps(SEGMENT_FORMAT, ensure_ascii=False)}")
    content = [{"type": "text", "text": head}, {"type": "text", "text": "原漫画页："}]
    content += [_image(m) for m in manga_files]
    content += [{"type": "text", "text": "本段分镜格："}, _image(panel_file),
                {"type": "text", "text": f"视频帧（共 {len(frames)} 帧，按时间排列）："}]
    content += _frames_parts(frames)
    return [{"role": "user", "content": content}]


def observe_messages(frames) -> list:
    """J4 stage A: frames only -- no manga, no storyboard, no facts (avoids reference-induced reading)."""
    head = f"{OBSERVE_TASK}\n\n返回格式示意：{json.dumps(OBSERVE_FORMAT, ensure_ascii=False)}"
    content = [{"type": "text", "text": head}, {"type": "text", "text": f"视频帧（共 {len(frames)} 帧，按时间排列）："}]
    content += _frames_parts(frames)
    return [{"role": "user", "content": content}]


def compare_messages(unit_id, segment, manga_files, panel_file, frames, observation) -> list:
    """J4 stage B: J3 task + J4 rules + the stage-A observation; same frames and references as J3."""
    facts = [{"id": f["id"], "question": f["question"]} for f in segment["required"]]
    probes = [{"id": f"{unit_id}-probe", "question": segment["probe"]}] if segment.get("probe") else []
    task = SEGMENT_TASK + STRICT_RULES + DETAIL_RULES + COMPARE_RULES
    fmt = dict(SEGMENT_FORMAT, **DEFECT_FORMAT)
    head = (f"{task}\n\n单元编号：{unit_id}\n剧情节拍：{segment['beat']}\n"
            f"必须核对的事实：{json.dumps(facts, ensure_ascii=False)}\n"
            f"观察项：{json.dumps(probes, ensure_ascii=False)}\n"
            f"允许的变化：{segment.get('allow', '镜头角度、景别和背景细节可以与分镜不同；不要求逐格复刻。')}\n"
            f"只看视频的观察记录：{json.dumps(observation, ensure_ascii=False)}\n"
            f"返回格式示意：{json.dumps(fmt, ensure_ascii=False)}")
    content = [{"type": "text", "text": head}, {"type": "text", "text": f"视频帧（共 {len(frames)} 帧，按时间排列）："}]
    content += _frames_parts(frames)
    content += [{"type": "text", "text": "原漫画页（只说明应该发生什么）："}] + [_image(m) for m in manga_files]
    content += [{"type": "text", "text": "本段分镜格（只说明应该发生什么）："}, _image(panel_file)]
    return [{"role": "user", "content": content}]


def local_messages(unit_id, panel_file, frames, crops, window, region_text, variant="L1") -> list:
    """L1: re-review of one suspicious window (dense frames + enlarged crops of the flagged box).
    L1b (R07, revised on the development story before the holdout stories): the box is the largest
    connected weak region, and the question also covers persistent contradictions with the panel."""
    task = LOCAL_TASK_V2 if variant == "L1b" else LOCAL_TASK
    head = (f"{task}\n\n单元编号：{unit_id}\n可疑窗口：{window[0]:.2f}s–{window[1]:.2f}s\n标记区域：{region_text}\n"
            f"返回格式示意：{json.dumps(LOCAL_FORMAT, ensure_ascii=False)}")
    content = [{"type": "text", "text": head}, {"type": "text", "text": f"窗口内及前后的整帧（{len(frames)} 帧）："}]
    content += _frames_parts(frames)
    if crops:
        content += [{"type": "text", "text": f"标记区域放大（{len(crops)} 帧）："}] + _frames_parts(crops, "C")
    content += [{"type": "text", "text": "本段分镜格（看完视频后再看）："}, _image(panel_file)]
    return [{"role": "user", "content": content}]


def spec_messages(spec_sentences, observation) -> list:
    """Text-only spec check: script specs (verbatim) vs a blind observation record (no images)."""
    head = (f"{SPEC_TASK}\n\n剧本规格（原文）：{json.dumps(spec_sentences, ensure_ascii=False)}\n"
            f"观察记录：{json.dumps(observation, ensure_ascii=False)}\n返回格式示意：{json.dumps(SPEC_FORMAT, ensure_ascii=False)}")
    return [{"role": "user", "content": [{"type": "text", "text": head}]}]


def summarize_spec(obj) -> dict:
    items = []
    for it in (obj or {}).get("items", []) or []:
        st = str(it.get("status", "")).strip().upper()
        items.append({"spec": str(it.get("spec", "")), "status": st if st in ("CONTRADICT", "CONSISTENT", "NOT_OBSERVED") else "INVALID",
                      "quote": str(it.get("quote", ""))})
    return {"items": items, "contradict": [i for i in items if i["status"] == "CONTRADICT" and i["quote"].strip()]}


def seam_messages(seam_id, seam, manga_files, panel_files, frames_before, frames_after, variant="S1") -> list:
    task = SEAM_TASK + (SEAM_DETAIL if variant == "S2" else "")
    head = (f"{task}\n\n接缝编号：{seam_id}\n切镜类型：{seam['type']}\n要检查的问题：{seam['check']}\n"
            f"允许的变化：{seam['allow']}\n返回格式示意：{json.dumps(SEAM_FORMAT, ensure_ascii=False)}")
    content = [{"type": "text", "text": head}, {"type": "text", "text": "原漫画页："}]
    content += [_image(m) for m in manga_files]
    content += [{"type": "text", "text": "前段与后段的分镜格："}] + [_image(p) for p in panel_files]
    content += [{"type": "text", "text": f"前段结尾（{len(frames_before)} 帧）："}] + _frames_parts(frames_before, "A")
    content += [{"type": "text", "text": f"后段开头（{len(frames_after)} 帧）："}] + _frames_parts(frames_after, "B")
    return [{"role": "user", "content": content}]


def pair_messages(story, manga_files, frames_x, frames_y) -> list:
    facts = [f["question"] for seg in story["segments"] for f in seg["required"]]
    head = (f"{PAIR_TASK}\n\n关键事实表：{json.dumps(facts, ensure_ascii=False)}\n"
            f"返回格式示意：{json.dumps(PAIR_FORMAT, ensure_ascii=False)}")
    content = [{"type": "text", "text": head}, {"type": "text", "text": "原漫画页："}]
    content += [_image(m) for m in manga_files]
    content += [{"type": "text", "text": f"视频 X（{len(frames_x)} 帧）："}] + _frames_parts(frames_x, "X")
    content += [{"type": "text", "text": f"视频 Y（{len(frames_y)} 帧）："}] + _frames_parts(frames_y, "Y")
    return [{"role": "user", "content": content}]


# ---------------------------------------------------------------- parsing & scoring

def extract_json(text: str):
    """First balanced JSON object in `text` (tolerates ```json fences and prose)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    if fence:
        text = fence.group(1)
    start = text.find("{")
    if start < 0:
        raise ValueError("no JSON object in reply")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError("unbalanced JSON object in reply")


def _norm_status(s) -> str:
    s = str(s).strip().upper()
    return s if s in STATUSES else "INVALID"


def _norm_value(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v) if float(v) in (0.0, 0.5, 1.0) else "INVALID"
    s = str(v).strip().upper()
    if s in ("UNKNOWN", "NA"):
        return s
    try:
        f = float(s)
        return f if f in (0.0, 0.5, 1.0) else "INVALID"
    except ValueError:
        return "INVALID"


def _times(xs):
    out = []
    for x in xs or []:
        try:
            out.append(float(str(x).rstrip("s")))
        except ValueError:
            pass
    return out


def score_items(items, names) -> dict:
    """Mean over applicable numeric items; UNKNOWN/NA/INVALID/missing are counted, not scored."""
    by_name = {}
    for it in items or []:
        nm = str(it.get("name", "")).strip()
        for want in names:
            if want in nm:
                by_name[want] = it
    values, flags = {}, {"UNKNOWN": [], "NA": [], "INVALID": [], "MISSING": []}
    for nm in names:
        it = by_name.get(nm)
        if it is None:
            flags["MISSING"].append(nm)
            continue
        v = _norm_value(it.get("score"))
        if isinstance(v, float):
            values[nm] = v
        else:
            flags[v].append(nm)
    score = round(sum(values.values()) / len(values), 4) if values else None
    return {"score": score, "values": values, **{k.lower(): v for k, v in flags.items()}}


def frame_times_ok(times, allowed, tol=0.06) -> bool:
    return all(any(abs(t - a) <= tol for a in allowed) for t in times)


def summarize_segment(obj, required_ids, frame_times) -> dict:
    facts = {}
    for f in obj.get("facts", []) or []:
        fid = str(f.get("id", "")).strip()
        if fid in required_ids:
            ev = _times(f.get("evidence"))
            facts[fid] = {"status": _norm_status(f.get("status")), "evidence": ev,
                          "evidence_on_frames": frame_times_ok(ev, frame_times) if ev else None,
                          "reason": f.get("reason", "")}
    for fid in required_ids:
        facts.setdefault(fid, {"status": "MISSING", "evidence": [], "evidence_on_frames": None, "reason": ""})
    items = score_items(obj.get("items"), SEGMENT_ITEMS)
    statuses = [v["status"] for v in facts.values()]
    located = [v["evidence_on_frames"] for v in facts.values() if v["status"] in ("PASS", "PARTIAL", "FAIL")]
    return {
        "q": items["score"], "items": items, "facts": facts,
        "fact_fail": any(s == "FAIL" for s in statuses),
        "fact_pass": sum(s == "PASS" for s in statuses),
        "fact_unknown": sum(s in ("UNKNOWN", "MISSING", "INVALID") for s in statuses),
        "located_ratio": round(sum(1 for x in located if x) / len(located), 3) if located else None,
        "review_needed": bool(obj.get("review_needed")) or items["score"] is None,
    }


def summarize_defects(obj) -> list:
    out = []
    for d in (obj or {}).get("defects", []) or []:
        t0, t1 = _times([d.get("t0")]), _times([d.get("t1")])
        out.append({"t0": t0[0] if t0 else None, "t1": t1[0] if t1 else (t0[0] if t0 else None),
                    "region": str(d.get("region", "")), "evidence": str(d.get("evidence", "")),
                    "severity": str(d.get("severity", "")), "uncertain": str(d.get("uncertain", ""))})
    return out


def summarize_observation(obj) -> dict:
    an = []
    for a in (obj or {}).get("anomalies", []) or []:
        t0, t1 = _times([a.get("t0")]), _times([a.get("t1")])
        an.append({"t0": t0[0] if t0 else None, "t1": t1[0] if t1 else (t0[0] if t0 else None),
                   "region": str(a.get("region", "")), "what": str(a.get("what", "")), "confidence": str(a.get("confidence", ""))})
    return {"shots": len((obj or {}).get("shots", []) or []), "anomalies": an}


def summarize_local(obj) -> dict:
    v = str((obj or {}).get("verdict", "")).strip().upper()
    t0, t1 = _times([(obj or {}).get("t0")]), _times([(obj or {}).get("t1")])
    return {"verdict": v if v in ("DEFECT", "LEGAL", "UNSURE") else "INVALID", "t0": t0[0] if t0 else None,
            "t1": t1[0] if t1 else None, "region": str((obj or {}).get("region", "")),
            "evidence": str((obj or {}).get("evidence", "")), "type": str((obj or {}).get("type", ""))}


def summarize_seam(obj, frame_times) -> dict:
    items = score_items(obj.get("items"), SEAM_ITEMS)
    ev = []
    for it in obj.get("items", []) or []:
        ev += _times(it.get("evidence_before")) + _times(it.get("evidence_after"))
    return {"e": items["score"], "items": items,
            "located_ratio": round(sum(frame_times_ok([t], frame_times) for t in ev) / len(ev), 3) if ev else None,
            "review_needed": bool(obj.get("review_needed")) or items["score"] is None}


def summarize_pair(obj) -> dict:
    def norm(v):
        v = str(v).strip()
        return v if v in ("X", "Y", "平", "无法判断") else "INVALID"
    dims = {d: norm((obj.get("dims") or {}).get(d)) for d in PAIR_DIMS}
    return {"overall": norm(obj.get("overall")), "dims": dims}


# ---------------------------------------------------------------- cached caller

@dataclass
class Judge:
    cache_dir: Path
    call_log: Path
    model: str = "ecnu-max"
    temperature: float | None = 0.0
    max_tokens: int = 3000
    transport: object = None          # for tests: callable(messages, **kw) -> response dict
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def key(self, messages, tag) -> str:
        """Hash of model, prompt version and message content with images replaced by their hashes."""
        def strip(part):
            if part.get("type") == "image_url":
                url = part["image_url"]["url"]
                return {"image_sha256": hashlib.sha256(url.encode()).hexdigest()}
            return part
        canon = [{"role": m["role"], "content": [strip(p) for p in m["content"]]} for m in messages]
        blob = json.dumps({"model": self.model, "prompt_version": PROMPT_VERSION, "tag": tag,
                           "temperature": self.temperature, "messages": canon},
                          ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def ask(self, messages, tag, meta=None, prompt_variant=None, sample_id=None, facts_version=None) -> dict:
        """Cached call. Returns {key, cached, raw_text, parsed|error, usage, elapsed_s, model}.

        prompt_variant (J1/J2), sample_id (repeat index) and facts_version are logged; the cache
        key already covers the full prompt text, so a different variant never hits a stale answer.
        """
        key = self.key(messages, tag)
        path = Path(self.cache_dir) / f"{key}.json"
        if path.exists():
            rec = json.loads(path.read_text(encoding="utf-8"))
            rec["cached"] = True
            return rec
        t0 = time.time()
        send = self.transport or ecnu_llm.chat
        resp = send(messages, model=self.model, max_tokens=self.max_tokens, temperature=self.temperature)
        elapsed = round(time.time() - t0, 2)
        text = ecnu_llm.text_of(resp)
        rec = {"key": key, "tag": tag, "prompt_version": PROMPT_VERSION, "requested_model": self.model,
               "returned_model": resp.get("model"), "usage": resp.get("usage"), "elapsed_s": elapsed,
               "n_images": sum(1 for m in messages for p in m["content"] if p.get("type") == "image_url"),
               "prompt_variant": prompt_variant, "sample_id": sample_id, "facts_version": facts_version,
               "meta": meta or {}, "raw_text": text, "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        try:
            rec["parsed"] = extract_json(text)
        except (ValueError, json.JSONDecodeError) as exc:
            rec["error"] = f"parse: {exc}"
        with self._lock:
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
            log = {k: rec[k] for k in ("key", "tag", "prompt_version", "prompt_variant", "sample_id", "facts_version",
                                       "requested_model", "returned_model", "usage", "elapsed_s", "n_images", "time_utc")}
            log["meta"] = rec["meta"]
            log["parse_ok"] = "parsed" in rec
            Path(self.call_log).parent.mkdir(parents=True, exist_ok=True)
            with open(self.call_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(log, ensure_ascii=False) + "\n")
        rec["cached"] = False
        return rec


# ---------------------------------------------------------------- aggregation over repeated samples

RESOLVED = ("PASS", "PARTIAL", "FAIL")


def majority(statuses):
    """Strict majority of PASS/PARTIAL/FAIL among all samples; otherwise UNRESOLVED.

    UNKNOWN, NA, MISSING and INVALID count as votes for nothing, so they can block a
    majority but never create one.  A required fact that stays UNRESOLVED is never
    treated as passed.
    """
    n = len(statuses)
    for s in RESOLVED:
        if sum(1 for x in statuses if x == s) * 2 > n:
            return s
    return "UNRESOLVED"


def aggregate_segment(summaries, required_ids) -> dict:
    """Combine per-sample segment summaries (from summarize_segment) into one unit score.

    q = mean of sample q; fact status = strict majority; the unit is `pending` when a
    required fact is UNRESOLVED (escalate: denser frames / more samples, then 待核).
    """
    qs = [s["q"] for s in summaries if s and s.get("q") is not None]
    facts = {}
    for fid in required_ids:
        votes = [(s["facts"].get(fid) or {}).get("status", "MISSING") if s else "MISSING" for s in summaries]
        facts[fid] = {"votes": votes, "status": majority(votes)}
    statuses = [f["status"] for f in facts.values()]
    return {"n": len(summaries), "q": round(sum(qs) / len(qs), 4) if qs else None, "q_samples": qs,
            "facts": facts, "fact_fail": any(s == "FAIL" for s in statuses),
            "pending": any(s == "UNRESOLVED" for s in statuses) or not qs}


def aggregate_seam(summaries) -> dict:
    es = [s["e"] for s in summaries if s and s.get("e") is not None]
    return {"n": len(summaries), "e": round(sum(es) / len(es), 4) if es else None, "e_samples": es,
            "pending": not es or len(es) * 2 <= len(summaries)}


def aggregate_with_escalation(main, escalation, required_ids) -> dict:
    """Main samples decide; only if a required fact is UNRESOLVED do escalation samples
    (denser frames) join the vote.  q always comes from the main samples.  Still
    unresolved -> pending (待核): not qualified, and never a reason to pay for regeneration."""
    agg = aggregate_segment(main, required_ids)
    agg["escalated"] = False
    if agg["pending"] and escalation:
        both = aggregate_segment(list(main) + list(escalation), required_ids)
        agg.update(facts=both["facts"], fact_fail=both["fact_fail"],
                   pending=any(f["status"] == "UNRESOLVED" for f in both["facts"].values()) or agg["q"] is None,
                   escalated=True)
    return agg

