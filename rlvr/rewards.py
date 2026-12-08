"""Conversational reward callbacks for TRL."""

from rlvr.verifiers import _validate_token_ids, parse_final_line, verify_final_line


def _contents(completions):
    if not isinstance(completions, list):
        raise ValueError("Expected a list of completions")
    texts = []
    for messages in completions:
        if (not isinstance(messages, list) or len(messages) != 1
                or not isinstance(messages[0], dict)
                or not isinstance(messages[0].get("content"), str)):
            raise ValueError("Invalid completion")
        texts.append(messages[0]["content"])
    return texts



def correctness_reward(completions, answer, completion_ids, **kwargs) -> list[float]:
    """Trả điểm C1 theo thứ tự batch, xem slide 79.

    completions là list completion hội thoại, mỗi phần tử là list một
    message có content kiểu str. Role có thể vắng. answer là list chuỗi
    đáp án C0 và completion_ids là list các list token ID. Ghép ba list
    với độ dài bằng nhau, lệch độ dài gây ValueError. args tùy chọn
    trong kwargs gồm max_len (mặc định 128), eos_token_id (mặc định None)
    và eos_token_ids (list EOS hoặc None). Hợp các EOS đã cung cấp.
    Nếu thiếu mọi EOS, coi như chưa gặp EOS. Dùng cùng miền token và
    giới hạn như is_truncated. Dữ liệu cấu trúc completion/token sai
    gây ValueError. Bỏ qua kwargs dư. Batch rỗng trả [].
    Ví dụ [[{'content': 'Đáp số: 12'}]], ['12'], [[4, 1]] với EOS 1
    và max_len=2 trả [1.0].
    """
    texts = _contents(completions)
    if not isinstance(answer, list) or not isinstance(completion_ids, list):
        raise ValueError("Invalid reward batch")
    if len(texts) != len(answer) or len(texts) != len(completion_ids):
        raise ValueError("Reward batch lengths differ")
    max_len = kwargs.get("max_len", 128)
    if type(max_len) is not int or max_len < 1:
        raise ValueError("Invalid token limit")
    eos = kwargs.get("eos_token_ids")
    eos = [] if eos is None else eos
    _validate_token_ids(eos)
    single_eos = kwargs.get("eos_token_id")
    if single_eos is not None:
        _validate_token_ids([single_eos])
        eos = [*eos, single_eos]
    eos = set(eos)
    scores = []
    for text, expected, ids in zip(texts, answer, completion_ids):
        _validate_token_ids(ids)
        truncated = len(ids) >= max_len and eos.isdisjoint(ids)
        scores.append(verify_final_line(text, expected, truncated))
    return scores


def format_reward(completions, **kwargs) -> list[float]:
    """Chấm định dạng C1 của từng content, xem slide 74 và 79.

    Dùng cùng cấu trúc completion và kiểm tra kiểu như correctness_reward.
    Bỏ qua mọi kwargs, gồm answer và metadata cắt. Trả 0.1 (float `0.1`) nếu C1
    parse được và 0.0 trong các ca còn lại, giữ nguyên thứ tự. Batch rỗng trả [].
    Ví dụ content 'Đáp số: -12' được 0.1 dù đáp án thật là 12.
    """
    return [0.1 if parse_final_line(text) is not None else 0.0 for text in _contents(completions)]


def overlong_penalty(completion_ids, max_len: int = 128, cache: int = 16, **kwargs) -> list[float]:
    """Tính phạt mềm theo độ dài thô, xem slide 64.

    Nhận list các list token ID hợp lệ như is_truncated, max_len và cache
    là int với 1 ≤ cache ≤ max_len. Dữ liệu sai gây ValueError. Bỏ qua
    kwargs dư. Tính cả EOS nếu có trong list. Giữ nguyên thứ tự batch.
    Điểm là 0.0 đến và gồm max_len-cache, giảm tuyến tính đến -1.0
    tại max_len, và giữ -1.0 sau đó. List token rỗng nhận 0.0.
    Ví dụ các độ dài 112, 120, 128, 129 cho 0.0, -0.5, -1.0, -1.0.
    """
    if (not isinstance(completion_ids, list) or type(max_len) is not int
            or type(cache) is not int or not 1 <= cache <= max_len):
        raise ValueError("Invalid length penalty parameters")
    start = max_len - cache
    scores = []
    for ids in completion_ids:
        _validate_token_ids(ids)
        excess = min(cache, max(0, len(ids) - start))
        scores.append(-excess / cache)
    return scores
