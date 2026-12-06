# StatVision Pro

Application web d'analyse statistique développée avec **Streamlit**, dans un style tableau de bord inspiré de R Shiny.
Elle couvre la statistique descriptive, l'analyse des données, les sondages et les séries temporelles, avec une
vérification des conditions d'utilisation avant chaque calcul.

## Modules

| Section | Contenu |
|---|---|
| Données | Import CSV/Excel, jeux de démonstration, typage des variables (quantitative, qualitative, identifiant, date) |
| Nettoyage | Valeurs manquantes, doublons, valeurs aberrantes (méthodes adaptées au type de variable) |
| Lignes & colonnes | Édition, recodage, nouvelles variables, standardisation, découpage en classes |
| Statistique descriptive | Exploration, visualisations, liaisons bivariées (choix automatique du test), inférence (IC et tests) |
| Analyse multidimensionnelle | ACP, AFC, classification (CAH, k-means, supervisée), régression linéaire et logistique |
| Sondages | Taille d'échantillon, tirage (simple, systématique, stratifié, grappes, PPS), estimation avec effet de plan |
| Séries temporelles | Décomposition, stationnarité (ADF/KPSS), ACF/PACF, lissage exponentiel, Holt-Winters, ARIMA/SARIMA |
| Sortie | Rapport PDF, historique des opérations, gestion du compte |

Principe de fonctionnement : les **identifiants ne sont jamais traités comme des mesures**, et chaque module
affiche ses conditions de validité (effectifs, normalité, colinéarité, KMO, etc.) avant de calculer.

## Installation locale

```bash
git clone https://github.com/TON_COMPTE/statvision-pro.git
cd statvision-pro
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run Appstat.py
```

## Comptes utilisateurs

La connexion et la création de compte utilisent par défaut une base SQLite locale (`statvision_users.db`, créée
automatiquement). Les mots de passe sont hachés (PBKDF2-SHA256 avec sel) et jamais stockés en clair. Après 5 échecs
de connexion, le compte est verrouillé 5 minutes.

**Comptes durables (recommandé en ligne).** Si l'adresse `DATABASE_URL` d'une base PostgreSQL (Neon, Supabase…) est
définie dans les secrets Streamlit ou en variable d'environnement, les comptes y sont stockés et survivent aux
redémarrages. Voir `.streamlit/secrets.toml.example`.

- Ne publiez jamais `statvision_users.db` ni `.streamlit/secrets.toml` (déjà dans `.gitignore`).
- Sur Streamlit Community Cloud, sans base externe, le disque est temporaire : les comptes sont perdus au redémarrage.

## Déploiement

1. Poussez le dépôt sur GitHub.
2. Sur [share.streamlit.io](https://share.streamlit.io), choisissez le dépôt, la branche `main` et le fichier `Appstat.py`.
3. Le thème clair est défini dans `.streamlit/config.toml`.

## Structure

```
Appstat.py              application complète
requirements.txt        dépendances
.streamlit/config.toml  thème
.streamlit/secrets.toml.example  modèle de configuration de la base
.gitignore              exclut la base des comptes
```

## Auteur

À compléter.
