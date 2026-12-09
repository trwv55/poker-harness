"""Recognize explicitly typed range notation, never infer a range from a player name."""
import re

from harness.analysis.charts import parse_range, to_notation

_TOKEN = re.compile(r'(?<!\w)([AKQJT98765432]{2}[so]?(?:\+|-[AKQJT98765432]{2}[so]?)?(?::(?:0(?:\.\d+)?|1(?:\.0+)?))?)(?!\w)',re.IGNORECASE)
_MARKER = re.compile(r'диапазон\w*|рендж\w*|\brange\b|\bпротив\b',re.IGNORECASE)


def _literal_candidate(text: str) -> tuple[str | None, str | None]:
    """Возвращает диапазон и ошибку записи после слова, задающего диапазон.

    Проверка продолжения токена не даёт регулярному выражению принять `AA` из
    ошибочного `AA:2` за корректную запись с весом по умолчанию 1.
    """
    if re.search(r'по\s+чарту|суж\w*\s+чарт', text, re.IGNORECASE):
        return None, None
    marker=_MARKER.search(text)
    if marker is None:
        return None, None
    tail=text[marker.end():]
    matches=list(_TOKEN.finditer(tail))
    if not matches:
        return None, None
    for match in matches:
        continuation=tail[match.end():]
        if re.match(r'\s*:',continuation) or re.match(r'\s*\.\s*\d',continuation):
            return None, 'некорректный вес; укажите число от 0 до 1'
    try:
        return canonical_literal(','.join(match.group(1) for match in matches)), None
    except ValueError as exc:
        return None, str(exc)


def canonical_literal(text: str) -> str:
    """Existing grammar; bare unpaired AK is shorthand for AKs, AKo."""
    parts=[]
    for token in re.split(r'[,\s]+',text.strip()):
        if not token:
            continue
        if re.fullmatch(r'[AKQJT98765432]{2}',token,re.IGNORECASE) and token[0].upper()!=token[1].upper():
            parts.extend([token.upper()+'s',token.upper()+'o'])
        else:
            parts.append(token)
    return to_notation(parse_range(','.join(parts)))


def user_literal_ranges(texts: list[str]) -> frozenset[str]:
    found=set()
    for text in texts:
        literal,error=_literal_candidate(text)
        if literal is not None and error is None:
            found.add(literal)
    return frozenset(found)


def user_literal_range_error(text: str) -> str | None:
    """Ошибка явно начатой записи диапазона, если игрок назвал некорректные токены."""
    _literal,error=_literal_candidate(text)
    return error
