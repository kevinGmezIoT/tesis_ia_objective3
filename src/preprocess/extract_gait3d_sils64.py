import argparse
import os
from pathlib import Path
import shutil
import zipfile

from tqdm import tqdm


def extract_sils64_from_zip(
    zip_path: Path,
    output_dir: Path,
    prefix: str = "Gait3D-pkls/Gait3D-sils-64-44-pkl/",
    force: bool = False,
) -> dict:
    if not zip_path.is_file():
        raise FileNotFoundError(f"Zip file not found: {zip_path}")

    output_dir.mkdir(parents=True, exist_ok=True)
    extracted = 0
    skipped = 0

    with zipfile.ZipFile(zip_path, "r") as zf:
        members = [
            info
            for info in zf.infolist()
            if not info.is_dir()
            and info.filename.startswith(prefix)
            and info.filename.endswith(".pkl")
        ]
        for info in tqdm(members, desc="Extracting Gait3D-sils-64-44-pkl"):
            rel_path = info.filename[len(prefix) :].lstrip("/")
            if not rel_path:
                continue
            dst_path = output_dir / rel_path
            if dst_path.exists() and not force:
                skipped += 1
                continue
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src_f, open(dst_path, "wb") as out_f:
                shutil.copyfileobj(src_f, out_f)
            extracted += 1

    return {"total_found": len(members), "extracted": extracted, "skipped_existing": skipped}


def main():
    parser = argparse.ArgumentParser(
        description="Extract only Gait3D-sils-64-44-pkl from Gait3D-pkls.zip (skipping SMPLs and 128x88)."
    )
    parser.add_argument("--zip-path", type=str, required=True, help="Path to Gait3D-pkls.zip")
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Destination folder for Gait3D-sils-64-44-pkl files.",
    )
    parser.add_argument(
        "--prefix",
        type=str,
        default="Gait3D-pkls/Gait3D-sils-64-44-pkl/",
        help="Archive prefix to extract.",
    )
    parser.add_argument(
        "--json-src",
        type=str,
        default=None,
        help="Optional path to Gait3D.json to copy alongside output-dir parent.",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite existing .pkl files.")
    args = parser.parse_args()

    stats = extract_sils64_from_zip(
        zip_path=Path(args.zip_path),
        output_dir=Path(args.output_dir),
        prefix=args.prefix,
        force=args.force,
    )
    if args.json_src and Path(args.json_src).is_file():
        dst_json = Path(args.output_dir).parent / "Gait3D.json"
        shutil.copy2(args.json_src, dst_json)
        print(f"Copied Gait3D.json -> {dst_json}")

    print(f"Extraction finished: {stats}")


if __name__ == "__main__":
    main()
