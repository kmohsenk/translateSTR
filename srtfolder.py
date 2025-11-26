import re
import os
import argparse
from pathlib import Path
from transformers import M2M100ForConditionalGeneration, M2M100Tokenizer
import torch
from tqdm import tqdm

# مدل
model_name = "facebook/m2m100_418M"
tokenizer = M2M100Tokenizer.from_pretrained(model_name)
model = M2M100ForConditionalGeneration.from_pretrained(model_name)

SRC_LANG = "en"
TGT_LANG = "fa"
tokenizer.src_lang = SRC_LANG

def read_srt(file_path):
    with open(file_path, "r", encoding="utf-8-sig") as f:
        content = f.read().strip()
    blocks = re.split(r"\n\s*\n", content)
    parsed = []
    for block in blocks:
        lines = block.strip().splitlines()
        if len(lines) >= 3:
            index = lines[0]
            timecode = lines[1]
            text = lines[2:]
            parsed.append((index, timecode, text))
    return parsed

def write_srt(blocks, file_path):
    with open(file_path, "w", encoding="utf-8-sig") as f:
        for idx, timecode, lines in blocks:
            f.write(f"{idx}\n{timecode}\n")
            for line in lines:
                f.write(line + "\n")
            f.write("\n")

def translate(text):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True)
    translated = model.generate(**inputs, forced_bos_token_id=tokenizer.get_lang_id(TGT_LANG))
    return tokenizer.batch_decode(translated, skip_special_tokens=True)[0]

def bilingualize_block(text_lines):
    bilingual = []
    for line in text_lines:
        if line.strip() == "":
            bilingual.append("")
            continue
        translated = translate(line)
        bilingual.append(line)       # EN
        bilingual.append(translated) # FA
    return bilingual

def make_output_path(input_path):
    p = Path(input_path)
    return str(p.with_name(p.stem + "-fa" + p.suffix))

def process_file(input_path: Path, index: int, total: int):
    print(f"\n🔁 [{index}/{total}] Processing: {input_path.name}")
    blocks = read_srt(input_path)
    output_blocks = []

    for idx, tc, lines in tqdm(blocks, desc=f"📄 {input_path.name}", unit="block"):
        bilingual_lines = bilingualize_block(lines)
        output_blocks.append((idx, tc, bilingual_lines))

    output_path = make_output_path(input_path)
    write_srt(output_blocks, output_path)
    print(f"✅ Saved: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Batch translate all .srt files in a folder to bilingual EN+FA using M2M100.")
    parser.add_argument("--folder", "-f", required=True, help="Path to folder containing .srt files")
    args = parser.parse_args()

    folder_path = Path(args.folder)
    if not folder_path.exists() or not folder_path.is_dir():
        print("❌ Folder not found.")
        return

    srt_files = sorted(folder_path.glob("*.srt"))
    if not srt_files:
        print("📂 No .srt files found in the folder.")
        return

    print(f"\n📁 Found {len(srt_files)} .srt files in folder: {folder_path}")

    for i, srt_file in enumerate(srt_files, start=1):
        process_file(srt_file, i, len(srt_files))

    print("\n🎉 All files processed!")

if __name__ == "__main__":
    main()