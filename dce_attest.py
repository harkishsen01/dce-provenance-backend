"""Signed root attestations for the DCE runtime.

An attestation binds a pipeline's Merkle root, hash-chain head and step count
to a signature made with a key held outside the ledger. A forger who rewrites
the ledger and recomputes a consistent root still cannot produce a valid
signature without that key.

Signers
-------
HmacSha256Signer  Standard library only (RFC 2104). Symmetric: whoever
                  verifies must also hold the secret key, so it suits a single
                  organisation with a key vault.
Ed25519Signer     Public-key signatures (RFC 8032). Anyone holding the public
                  key can verify. Requires the optional `cryptography` package.
"""
from __future__ import annotations

import hashlib
import hmac
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Optional, Protocol

from dce_runtime import DeterministicContextRuntime, canonical_json

ATTESTATION_DOMAIN = b"DCE-ATTESTATION-v1\x00"


class Signer(Protocol):
    key_id: str
    algorithm: str

    def sign(self, payload: bytes) -> str: ...


class Verifier(Protocol):
    key_id: str
    algorithm: str

    def verify(self, payload: bytes, signature_hex: str) -> bool: ...


@dataclass(frozen=True)
class RootAttestation:
    merkle_root: str
    chain_head: str
    n_steps: int
    issued_at: str          # UTC ISO-8601; not part of the Merkle root
    key_id: str
    algorithm: str
    signature: str

    def signed_payload(self) -> bytes:
        fields = asdict(self)
        fields.pop("signature")
        return ATTESTATION_DOMAIN + canonical_json(fields).encode("utf-8")

    def to_json(self) -> str:
        return canonical_json(asdict(self))


class HmacSha256Signer:
    algorithm = "HMAC-SHA256"

    def __init__(self, key: bytes, key_id: str):
        if len(key) < 32:
            raise ValueError("use a key of at least 32 random bytes")
        self._key, self.key_id = key, key_id

    def sign(self, payload: bytes) -> str:
        return hmac.new(self._key, payload, hashlib.sha256).hexdigest()

    def verify(self, payload: bytes, signature_hex: str) -> bool:
        return hmac.compare_digest(self.sign(payload), signature_hex)


class Ed25519Signer:
    algorithm = "Ed25519"

    def __init__(self, private_key, key_id: str):
        self._key, self.key_id = private_key, key_id

    @classmethod
    def generate(cls, key_id: str) -> "Ed25519Signer":
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        return cls(Ed25519PrivateKey.generate(), key_id)

    def public_key_bytes(self) -> bytes:
        from cryptography.hazmat.primitives import serialization
        return self._key.public_key().public_bytes(
            serialization.Encoding.Raw, serialization.PublicFormat.Raw)

    def sign(self, payload: bytes) -> str:
        return self._key.sign(payload).hex()


class Ed25519Verifier:
    algorithm = "Ed25519"

    def __init__(self, public_key_bytes: bytes, key_id: str):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        self._key, self.key_id = Ed25519PublicKey.from_public_bytes(public_key_bytes), key_id

    def verify(self, payload: bytes, signature_hex: str) -> bool:
        from cryptography.exceptions import InvalidSignature
        try:
            self._key.verify(bytes.fromhex(signature_hex), payload)
            return True
        except (InvalidSignature, ValueError):
            return False


def attest(runtime: DeterministicContextRuntime, signer: Signer,
           issued_at: Optional[str] = None) -> RootAttestation:
    """Sign the current state of the persisted ledger."""
    head = runtime.verify_chain()
    if head is None:
        raise ValueError("refusing to attest: hash chain does not verify")
    unsigned = RootAttestation(
        merkle_root=runtime.ledger_merkle_root(),
        chain_head=head,
        n_steps=len(runtime.load_ledger()),
        issued_at=issued_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        key_id=signer.key_id,
        algorithm=signer.algorithm,
        signature="",
    )
    sig = signer.sign(unsigned.signed_payload())
    return RootAttestation(**{**asdict(unsigned), "signature": sig})


def verify_attestation(runtime: DeterministicContextRuntime, att: RootAttestation,
                       verifier: Verifier) -> bool:
    """True only if the signature is valid AND the ledger, recomputed from its
    persisted rows, still matches the attested root, chain head and size."""
    if (att.key_id, att.algorithm) != (verifier.key_id, verifier.algorithm):
        return False
    if not verifier.verify(att.signed_payload(), att.signature):
        return False
    head = runtime.verify_chain()
    return (
        head is not None
        and head == att.chain_head
        and runtime.ledger_merkle_root() == att.merkle_root
        and len(runtime.load_ledger()) == att.n_steps
    )
