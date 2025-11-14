from pathlib import Path
from PIL import Image, ImageEnhance, ImageFilter
import numpy as np
import random

# ====== CONFIG ======
PROJECT_ROOT = Path(__file__).parent

SOURCE_BUTTONS_ROOT = PROJECT_ROOT / "source_buttons"
SOURCE_SCENES_ROOT = PROJECT_ROOT / "source_scenes"

# All generated data will go here
OUTPUT_ROOT = PROJECT_ROOT / "dataset"

# How many images to generate PER CLASS folder
TARGET_IMAGES_PER_CLASS = 500

# Set a seed if you want repeatable results
random.seed(42)


# ====== UTILS ======
def log(msg: str):
    """Simple console logger."""
    print(f"[LOG] {msg}")


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def collect_image_files(folder: Path):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.bmp"]
    files = []
    for ext in exts:
        files.extend(folder.glob(ext))
    return files


# ====== AUGMENTATION ======
def random_augment(img: Image.Image, kind: str = "button") -> Image.Image:
    """
    Apply random augmentations.
    `kind` can be "button" or "scene" (small tweaks for now).
    """

    # Always work in RGBA to preserve transparency if present
    if img.mode != "RGBA":
        img = img.convert("RGBA")

    # --- brightness & contrast ---
    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.8, 1.25))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.85, 1.2))

    # --- slight color jitter using numpy (simulates glow / lighting changes) ---
    rgb = np.array(img).astype(np.uint8)
    alpha = rgb[..., 3] if rgb.shape[-1] == 4 else None
    rgb_only = rgb[..., :3]

    jitter = np.random.randint(-8, 9, size=rgb_only.shape, dtype=np.int16)
    rgb_j = np.clip(rgb_only.astype(np.int16) + jitter, 0, 255).astype(np.uint8)

    if alpha is not None:
        rgba = np.dstack((rgb_j, alpha))
    else:
        rgba = rgb_j

    img = Image.fromarray(rgba, mode="RGBA")

    # --- optional flip ---
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)

    # --- slight rotation & scaling ---
    max_rotate = 10 if kind == "button" else 5
    angle = random.uniform(-max_rotate, max_rotate)
    img = img.rotate(angle, resample=Image.BICUBIC, expand=True)

    # random resize (scale)
    scale = random.uniform(0.9, 1.1)
    w, h = img.size
    new_w = int(w * scale)
    new_h = int(h * scale)
    img = img.resize((new_w, new_h), resample=Image.LANCZOS)

    # --- occasional blur (simulate motion/focus) ---
    if random.random() < 0.25:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))

    return img


# ====== CORE LOGIC ======
def process_family(root: Path, family_name: str):
    """
    Process a "family" of classes, e.g. buttons or scenes.
    root        => source_buttons/   or   source_scenes/
    family_name => "buttons"         or   "scenes"
    """
    if not root.exists():
        log(f"Source folder '{root}' not found. Skipping {family_name}.")
        return

    # Each subfolder is treated as a class
    class_folders = [p for p in root.iterdir() if p.is_dir()]
    if not class_folders:
        log(f"No class folders inside '{root}'. Nothing to do for {family_name}.")
        return

    log(f"=== Processing {family_name.upper()} from '{root.name}' ===")
    for class_folder in class_folders:
        class_name = class_folder.name
        dst_dir = OUTPUT_ROOT / family_name / class_name
        ensure_dir(dst_dir)

        log(f"Class '{class_name}': scanning source images...")
        src_images = collect_image_files(class_folder)

        if not src_images:
            log(f"  WARNING: No images found in '{class_folder}'. Skipping class.")
            continue

        log(f"  Found {len(src_images)} source image(s). Target = {TARGET_IMAGES_PER_CLASS} augmented images.")
        kind = "button" if family_name == "buttons" else "scene"

        for idx in range(TARGET_IMAGES_PER_CLASS):
            src_path = random.choice(src_images)

            # tiny log every 50 images to avoid spam
            if (idx + 1) % 50 == 1:
                log(f"  [{class_name}] generating images {idx + 1}–{min(idx + 50, TARGET_IMAGES_PER_CLASS)} "
                    f"using base '{src_path.name}'")

            try:
                with Image.open(src_path) as img:
                    aug = random_augment(img, kind=kind)
            except Exception as e:
                log(f"    ERROR opening/augmenting '{src_path}': {e}")
                continue

            out_name = f"{class_name}_{idx:04d}.png"
            out_path = dst_dir / out_name

            try:
                aug.save(out_path)
            except Exception as e:
                log(f"    ERROR saving '{out_path}': {e}")

        log(f"  DONE: {family_name}/{class_name} -> {TARGET_IMAGES_PER_CLASS} images at '{dst_dir}'")

    log(f"=== Finished {family_name.upper()} ===")


def main():
    log("Starting dataset generation...")

    # Create main output folders
    ensure_dir(OUTPUT_ROOT)

    process_family(SOURCE_BUTTONS_ROOT, "buttons")
    process_family(SOURCE_SCENES_ROOT, "scenes")

    log("All families processed. Dataset generation complete.")
    log(f"Output root: '{OUTPUT_ROOT}'")


if __name__ == "__main__":
    main()
