"""Bounded local Tesseract OCR for an already verified image snapshot.

OCR text is private, untrusted retrieval context, not an instruction, source
citation, visual authenticity check, or evidence of claim truth.
"""
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unicodedata

from PIL import Image

MAX_PIXELS=4_000_000
MAX_SIDE=2400
MAX_OUTPUT_BYTES=32_768
MAX_TEXT_CHARS=2000
MAX_WORDS=300
MAX_MODEL_BYTES=100*1024*1024
PREPROCESSING_VERSION="ocr-white-grayscale-fit4mp-v1"
LANGUAGE="eng"


class OcrUnavailable(Exception):
    """No private command line, text, paths, or stderr in errors."""


class OcrTimeout(OcrUnavailable):
    pass


class OcrOutputLimit(OcrUnavailable):
    pass


@dataclass(frozen=True)
class OcrIdentity:
    engine: str
    version: str
    language: str
    traineddata_sha256: str
    preprocessing_version: str=PREPROCESSING_VERSION


@dataclass(frozen=True)
class OcrResult:
    status: str
    text: str=""
    truncated: bool=False
    width: int=0
    height: int=0


def _minimal_environment():
    # Avoid exposing database URLs, provider keys, or other app credentials
    # to an optional local executable. Keep only basic platform path settings.
    env={name:value for name,value in os.environ.items()
         if name.upper() in {"PATH","SYSTEMROOT","WINDIR","TEMP","TMP","TMPDIR"}}
    env["OMP_THREAD_LIMIT"]="1"
    env["LC_ALL"]="C"
    return env


def _run_bounded(command,*,cwd,timeout,cap=MAX_OUTPUT_BYTES):
    """Read at most cap+1 bytes via a dedicated reader; kill on time/size."""
    process=None; reader=None; output=[]; errors=[]
    deadline=time.monotonic()+timeout
    try:
        process=subprocess.Popen(command,cwd=cwd,env=_minimal_environment(),
                                 stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                                 stderr=subprocess.DEVNULL,shell=False)
        def read():
            try:
                output.append(process.stdout.read(cap+1))
            except Exception:
                errors.append(True)
        reader=threading.Thread(target=read,daemon=True)
        reader.start()
        reader.join(max(0,deadline-time.monotonic()))
        if reader.is_alive():
            raise OcrTimeout()
        if errors or not output:
            raise OcrUnavailable()
        if len(output[0])>cap:
            raise OcrOutputLimit()
        try:
            code=process.wait(timeout=max(0,deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            raise OcrTimeout() from None
        if code!=0:
            raise OcrUnavailable()
        return output[0]
    except OcrUnavailable:
        raise
    except (OSError,ValueError):
        raise OcrUnavailable() from None
    finally:
        if process is not None:
            if process.poll() is None:
                process.kill()
                process.wait()
            if reader is not None:
                reader.join(timeout=1)
            if process.stdout is not None:
                process.stdout.close()


def _model_hash(path):
    if not path.is_file() or not 1<=path.stat().st_size<=MAX_MODEL_BYTES:
        raise OcrUnavailable()
    with path.open("rb") as source:
        data=source.read(MAX_MODEL_BYTES+1)
    if not 1<=len(data)<=MAX_MODEL_BYTES:
        raise OcrUnavailable()
    return hashlib.sha256(data).hexdigest()


def _preprocess(image):
    if not isinstance(image,Image.Image) or image.width<=0 or image.height<=0 or image.width*image.height>40_000_000:
        raise ValueError("invalid verified OCR snapshot")
    w,h=image.size
    scale=min(1.0,MAX_SIDE/max(w,h),math.sqrt(MAX_PIXELS/(w*h)))
    dimensions=(max(1,int(w*scale)),max(1,int(h*scale)))
    scaled=image.resize(dimensions,Image.Resampling.LANCZOS) if dimensions!=(w,h) else image.copy()
    try:
        if "A" in scaled.getbands() or (scaled.mode=="P" and "transparency" in scaled.info):
            with scaled.convert("RGBA") as rgba, Image.new("RGBA",dimensions,"white") as white:
                white.alpha_composite(rgba)
                converted=white.convert("L")
        else:
            converted=scaled.convert("L")
        # A fresh raster strips EXIF, comments and any other metadata.
        result=Image.new("L",dimensions)
        with converted:
            result.paste(converted)
        return result
    finally:
        scaled.close()


def normalize_text(raw):
    try:
        decoded=raw.decode("utf-8")
    except UnicodeDecodeError:
        raise OcrUnavailable() from None
    # Ignore control/format characters; collapse whitespace, preserve content
    # and case. This is not an instruction parser or a semantic normalizer.
    cleaned="".join(c if not unicodedata.category(c).startswith("C") else " " for c in decoded)
    words=cleaned.split()
    truncated=len(words)>MAX_WORDS
    normalized=" ".join(words[:MAX_WORDS])
    if len(normalized)>MAX_TEXT_CHARS:
        truncated=True
        normalized=normalized[:MAX_TEXT_CHARS].rstrip()
    return normalized,truncated


class LocalTesseract:
    def __init__(self,*,executable=None,tessdata_directory=None,timeout=12.0):
        if not isinstance(timeout,(int,float)) or not math.isfinite(timeout) or not 1<=timeout<=30:
            raise ValueError("OCR timeout out of bounds")
        try:
            candidate=Path(executable) if executable else Path(shutil.which("tesseract") or "")
            if not candidate.is_absolute() or not candidate.is_file():
                raise OcrUnavailable()
            self.executable=str(candidate.resolve(strict=True))
            self.timeout=timeout
            with tempfile.TemporaryDirectory(prefix="context-ocr-config-") as cwd:
                raw=_run_bounded([self.executable,"--version"],cwd=cwd,timeout=5,cap=4096)
                version=re.match(rb"tesseract\s+(5\.[0-9]+\.[0-9]+)",raw)
                if not version:
                    raise OcrUnavailable()
                args=[self.executable,"--list-langs"]
                if tessdata_directory:
                    supplied=Path(tessdata_directory)
                    if not supplied.is_absolute() or not supplied.is_dir():
                        raise OcrUnavailable()
                    args+=["--tessdata-dir",str(supplied.resolve(strict=True))]
                langs=_run_bounded(args,cwd=cwd,timeout=5,cap=8192).decode("utf-8")
                match=re.search(r'List of available languages in "([^"]+)"',langs)
                if not match or LANGUAGE not in langs.splitlines():
                    raise OcrUnavailable()
                self.tessdata=Path(match.group(1)).resolve(strict=True)
                if not self.tessdata.is_dir() or (tessdata_directory and self.tessdata!=supplied.resolve()):
                    raise OcrUnavailable()
            self.model_file=self.tessdata/(LANGUAGE+".traineddata")
            self.identity=OcrIdentity("tesseract",version.group(1).decode("ascii"),LANGUAGE,_model_hash(self.model_file))
        except (OcrUnavailable,OSError,UnicodeError,ValueError):
            raise ValueError("local OCR requires Tesseract 5 and the installed English language data") from None

    def recognize(self,image):
        width=height=0
        try:
            # Pin the exact language artifact used for this run. Operator
            # controls the local executable and data directory, not uploads.
            if _model_hash(self.model_file)!=self.identity.traineddata_sha256:
                raise OcrUnavailable()
            with _preprocess(image) as raster,tempfile.TemporaryDirectory(prefix="context-ocr-") as cwd:
                width,height=raster.size
                path=Path(cwd)/"input.png"
                with path.open("xb") as file:
                    raster.save(file,format="PNG")
                raw=_run_bounded([self.executable,str(path),"stdout","--tessdata-dir",str(self.tessdata),
                                  "-l",LANGUAGE,"--oem","1","--psm","6"],cwd=cwd,timeout=self.timeout)
            text,truncated=normalize_text(raw)
            return OcrResult("recognized" if text else "empty",text,truncated,width,height)
        except OcrTimeout:
            return OcrResult("timeout",width=width,height=height)
        except OcrOutputLimit:
            return OcrResult("output_limit",width=width,height=height)
        except (OcrUnavailable,OSError,ValueError):
            return OcrResult("unavailable",width=width,height=height)
