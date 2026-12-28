"""Prépare data/{train,val,test}/{cat,fish} à partir de Tiny ImageNet (sous-ensemble officiel d'ImageNet, 64x64).

cat  : tabby, Persian cat, Egyptian cat
fish : goldfish (seul poisson de Tiny ImageNet)
"""
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"   # environ 240 Mo
ZIP = ROOT / "tiny-imagenet-200.zip"
CLASSES = {"cat": ["n02123045", "n02123394", "n02124075"], "fish": ["n01443537"]}
TAILLES = {"train": 350, "val": 75, "test": 75}              # images par classe


def progression(blocs, taille_bloc, total):
    print(f"\r{min(100, blocs * taille_bloc * 100 // max(total, 1))} %", end="", flush=True)


def main():
    if not ZIP.exists():
        print("Téléchargement de Tiny ImageNet (environ 240 Mo)...")
        partiel = ZIP.with_suffix(".part")
        urllib.request.urlretrieve(URL, partiel, progression)
        partiel.rename(ZIP)
        print()

    data = ROOT / "data"
    if data.exists():                       # on met de côté les anciennes images sans les supprimer
        n = 1
        while (ROOT / f"data_ancien_{n}").exists():
            n += 1
        data.rename(ROOT / f"data_ancien_{n}")

    rng = random.Random(42)
    with zipfile.ZipFile(ZIP) as z:
        noms = z.namelist()
        for klass, wnids in CLASSES.items():
            total = sum(TAILLES.values())
            images = []
            for i, wnid in enumerate(wnids):
                quota = total // len(wnids) + (i < total % len(wnids))
                candidats = sorted(n for n in noms
                                   if f"train/{wnid}/images/" in n and n.endswith(".JPEG"))
                images += rng.sample(candidats, quota)
            rng.shuffle(images)
            debut = 0
            for split, taille in TAILLES.items():
                dossier = data / split / klass
                dossier.mkdir(parents=True, exist_ok=True)
                for nom in images[debut:debut + taille]:
                    with z.open(nom) as src, open(dossier / (Path(nom).stem + ".jpg"), "wb") as dst:
                        shutil.copyfileobj(src, dst)
                debut += taille
                print(f"  data/{split}/{klass} : {len(list(dossier.glob('*.jpg')))}")


if __name__ == "__main__":
    main()
