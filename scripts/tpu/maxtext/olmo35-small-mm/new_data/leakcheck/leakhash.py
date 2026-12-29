"""Shared hashing code for the test-leak check.

``norm_q`` and ``hash_pil`` are copied exactly from Rustin's
/weka/oe-training-default/rustin/mmsft/v5_data/scripts/build_eval_index.py, so entries hashed here are
comparable with his 106,623 entries. ``thumb_of`` adds a 32x32 grayscale thumbnail used only to verify
near-duplicate candidates (it is a perceptual signature, not an image copy).
"""
from __future__ import annotations

import hashlib
import io
import os
import re

import numpy as np
from PIL import Image, ImageOps

# Infographics and 4K screenshots exceed PIL's default bomb limit; a skipped image is a hole in the list.
Image.MAX_IMAGE_PIXELS = None

THUMB = 32


def norm_q(text: str) -> str:
    if not text:
        return ""
    s = re.sub(r"<image\s*\d*>", " ", str(text), flags=re.I)
    s = re.sub(r"\s+", " ", s.lower()).strip()
    s = re.sub(r"[^a-z0-9 ]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def hash_pil(im: Image.Image) -> tuple[int, str]:
    g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    d = int(np.packbits((g[:, 1:] > g[:, :-1]).flatten()).view(">u8")[0])
    m = hashlib.md5(np.asarray(im.convert("RGB").resize((256, 256))).tobytes()).hexdigest()
    return d, m


def thumb_of(im: Image.Image) -> np.ndarray:
    return np.asarray(im.convert("L").resize((THUMB, THUMB), Image.BILINEAR), dtype=np.uint8)


def to_images(obj) -> list[Image.Image]:
    """Resolve a reference (path, bytes, PIL image, HF image dict, zero-arg callable, or a list of those)."""
    if obj is None:
        return []
    if isinstance(obj, Image.Image):
        return [obj]
    if isinstance(obj, (str, os.PathLike)):
        return [Image.open(obj)]
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return [Image.open(io.BytesIO(bytes(obj)))]
    if isinstance(obj, dict):
        if obj.get("bytes"):
            return [Image.open(io.BytesIO(obj["bytes"]))]
        if obj.get("path"):
            return [Image.open(obj["path"])]
        raise ValueError("image dict without bytes or path")
    if isinstance(obj, np.ndarray):
        return [Image.fromarray(obj)]
    if isinstance(obj, (list, tuple)):
        out = []
        for x in obj:
            out.extend(to_images(x))
        return out
    if callable(obj):
        return to_images(obj())
    raise TypeError(f"cannot resolve image reference of type {type(obj).__name__}")


def signatures(im: Image.Image, with_exif_variant: bool = True):
    """[(variant, dhash, md5, width, height, thumb_bytes)] for one image.

    The first entry hashes the pixels as stored (what Rustin's index does). If the file carries an EXIF
    orientation other than 1, a second entry hashes the transposed image, so a loader that applies the
    orientation on either side still matches.
    """
    w, h = im.size
    d, m = hash_pil(im)
    out = [("", d, m, w, h, thumb_of(im).tobytes())]
    if with_exif_variant:
        try:
            ori = im.getexif().get(0x0112)
        except Exception:
            ori = None
        if ori not in (None, 1):
            im2 = ImageOps.exif_transpose(im)
            d2, m2 = hash_pil(im2)
            if m2 != m:
                out.append(("exif", d2, m2, im2.size[0], im2.size[1], thumb_of(im2).tobytes()))
    return out
