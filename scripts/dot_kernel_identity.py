"""Resolve an accepted private kernel for readback. Pure, no API or writes.

Use the actual save receipt with a fully paginated mine=True catalog. A title
match is a *read candidate* only. Verify native version and original output
signature separately. Never reinterpret missing evidence as permission to save.
"""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class ReadTarget:
    ref: str
    version: str
    evidence: str


def _canonical(value, owner):
    value = re.sub(r"^(?:https://(?:www\.)?kaggle\.com)?/?code/", "",
                   value.strip().lower()).strip("/")
    if not re.fullmatch(re.escape(owner) + r"/[a-z0-9][a-z0-9_-]*", value):
        raise ValueError("unexpected owner or ref")
    return value


def resolve_read_target(*, owner, receipt, title, catalog, denied=()):
    """Catalog rows must have normalized ref/title and optional kernelId.

    'ref' in receipt must come from the server response. A requested slug
    is deliberately not an input. A slug-only save reply still needs lookup.
    """
    kid = receipt.get('kernelId')
    version = receipt.get('versionNumber')
    if type(kid) is not int or kid < 1 or type(version) is not int or version < 1:
        raise ValueError("incomplete receipt")
    if not title.strip() or not re.fullmatch(r'[a-z0-9_-]+', owner):
        raise ValueError("bad title or owner")
    actual = receipt.get('ref') or ''
    by_response = _canonical(actual, owner) if '/' in actual else None
    by_id, by_title, conflicting = set(), set(), set()
    for row in catalog:
        ref = _canonical(row["ref"], owner)
        ident = row.get("kernelId")
        if ident is not None:
            if str(ident) == str(kid):
                by_id.add(ref)
            else:
                conflicting.add(ref)
        if row.get('title') == title:
            by_title.add(ref)
    if len(by_id)>1 or (by_response and by_id and by_response not in by_id):
        raise ValueError("conflicting identity")
    if by_response:
        ref, proof = by_response, 'save_ref'
    elif by_id:
        ref, proof = next(iter(by_id)), 'kernel_id'
    elif len(by_title)==1:
        ref, proof = next(iter(by_title)), 'title_only_verify_signature'
    else:
        raise ValueError("no unique owned read target")
    if ref in conflicting or ref in {_canonical(d, owner) for d in denied}:
        raise ValueError("conflicting or already denied address")
    return ReadTarget(ref, f'v{version}', proof)
