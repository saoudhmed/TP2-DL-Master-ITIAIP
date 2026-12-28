# TP2 — Réseaux de neurones à propagation avant (MLP) avec PyTorch

Master ITIAIP (S3), module *Apprentissage Profond et Réseaux de Neurones*, ESEF Béni Mellal (USMS).

| Exercice | Modèle | Résultat sur le test |
|---|---|---|
| 1. Point dans un triangle | MLP 2-3-1 | accuracy 98,22 % |
| 1. Point dans un triangle | MLP 2-16-16-1 | accuracy 99,62 % |
| 2. Chats / poissons | MLP 12288-512-128-2 | accuracy 86,0 % |
| 3. California Housing | MLP 8-128-64-32-1 | RMSE 0,487 · R² 0,821 |

Exercice 2 : images de Tiny ImageNet (700 / 150 / 150) ; la classe « fish » ne contient que des poissons rouges.

Compte rendu : `report/Compte_rendu_TP2.docx`.

## Exécution

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
python download.py            # exercice 2 : Tiny ImageNet (cat = 3 races, fish = goldfish)
```

Ouvrir ensuite `TP2_MLP.ipynb` puis **Restart & Run All**.
