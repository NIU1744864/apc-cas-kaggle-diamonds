# Diamants sota el microscopi: predicció del preu amb regressió

Projecte de regressió supervisada per estimar el preu (`price`) d'un diamant a partir de les seves característiques físiques i de qualitat.

**Autors:** Víctor Titos Molero i Arnau Cuixart Martín.

## Pregunta i objectiu

Fins a quin punt podem predir el preu d'un diamant a partir del seu pes, les dimensions i les característiques de qualitat? L'objectiu és entrenar i comparar models de regressió i seleccionar el que minimitza l'error absolut mitjà (MAE).

La variable objectiu és `price`, expressada en dòlars. Les variables d'entrada són `carat`, `cut`, `color`, `clarity`, `depth`, `table`, `x`, `y` i `z`.

## Dades

Fem servir el conjunt de dades **Diamonds** de Kaggle: [Kaggle - Diamonds](https://www.kaggle.com/datasets/shivam2503/diamonds). El fitxer `diamonds.csv` s'inclou al repositori perquè és prou petit per distribuir-lo directament.

El CSV conté 53.940 observacions. La columna `Unnamed: 0` és un identificador de fila i no s'utilitza com a variable predictora. El preu va de 326 a 18.823 dòlars i la mediana és de 2.401 dòlars.

A la revisió inicial no hi ha valors nuls. S'hi detecten 146 files duplicades, que es mantenen, i 23 files amb alguna dimensió (`x`, `y` o `z`) sospitosa: valor igual o inferior a zero, o superior a 20. Aquestes mesures es converteixen en valors absents i s'imputen dins del `Pipeline`.

## Metodologia

- **Partició:** 80% de desenvolupament i 20% de test amb `GroupShuffleSplit` i llavor aleatòria 42.
- **Agrupació:** les files amb el mateix perfil de variables d'entrada (`X`) es mantenen dins de la mateixa partició. També s'utilitza `GroupKFold` amb tres folds per evitar que un mateix perfil aparegui simultàniament a entrenament i validació.
- **Pretractament:** imputació de variables numèriques amb la mediana; imputació de categòriques amb la moda i codificació `OneHotEncoder`. `StandardScaler` s'aplica als models que el necessiten (SGD i KNN). Les transformacions s'ajusten dins del `Pipeline` i de cada fold.
- **Mètrica:** s'utilitza MAE per seleccionar els models perquè expressa l'error mitjà en dòlars i és fàcil d'interpretar. També es reporten RMSE i R² en l'avaluació final.
- **Models:** es comparen SGD lineal amb penalització L2, KNN i Random Forest amb cerca d'hiperparàmetres mitjançant `GridSearchCV`. La regressió lineal clàssica i l'arbre de decisió s'inclouen com a models de referència.

## Resultats principals

Amb validació creuada agrupada, els MAE obtinguts són:

| Model | MAE de validació |
|---|---:|
| Random Forest | 283,13 |
| KNN | 350,01 |
| Arbre de decisió (referència) | 334,25 |
| SGD lineal + L2 | 737,99 |
| Regressió lineal (referència) | 738,31 |

El model seleccionat és **Random Forest**, amb `max_depth=None` i `min_samples_leaf=3`. La cerca s'ha fet amb 25 arbres i el model final s'ha reentrenat amb 150 arbres sobre tot el conjunt de desenvolupament.

En la partició de test (10.775 observacions), el Random Forest obté:

- **MAE:** 273,13 dòlars.
- **RMSE:** 550,95 dòlars.
- **R²:** 0,9811.

La importància de variables del Random Forest concentra el 63,7% en `carat` i el 25,2% en `y`. Aquesta importància descriu l'ús que en fa el model i no s'ha d'interpretar com una relació causal.

## Cas d'ús i limitacions

El model pot servir com a estimació orientativa per obtenir un preu de referència o detectar anuncis que s'allunyen del preu esperat per a diamants amb característiques semblants. No és una taxació professional. L'error absolut augmenta en els diamants més cars, i les dades i la partició utilitzades limiten la generalització dels resultats.

## Estructura del repositori

```text
apc-cas-kaggle-diamonds/
├── diamonds.csv
├── Diamants.ipynb
├── README.md
└── requirements.txt
```

## Com executar el projecte

Cal tenir Python 3 i executar les ordres des de la carpeta arrel del repositori, on es troben el notebook i el CSV.

1. Clonar el repositori:

   ```bash
   git clone https://github.com/NIU1744864/apc-cas-kaggle-diamonds.git
   cd apc-cas-kaggle-diamonds
   ```

2. Crear i activar un entorn virtual (exemple per a macOS/Linux):

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

   A Windows PowerShell, activar-lo amb:

   ```powershell
   .venv\Scripts\Activate.ps1
   ```

3. Instal·lar les dependències:

   ```bash
   pip install -r requirements.txt
   ```

4. Obrir el notebook i executar totes les cel·les en ordre:

   ```bash
   jupyter lab Diamants.ipynb
   ```

La llavor aleatòria del projecte és `42`. El notebook llegeix `diamonds.csv` amb una ruta relativa; per això s'ha d'obrir i executar des de la carpeta arrel del repositori.
