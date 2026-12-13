# Diamants sota el microscopi: predicció del preu amb regressió

Projecte de regressió supervisada per estimar el preu (`price`) d'un diamant a partir de les seves característiques físiques i de qualitat.

**Autors:** Víctor Titos Molero i Arnau Cuixart Martín.

## Pregunta i objectiu

Fins a quin punt podem predir el preu d'un diamant a partir del seu pes, les dimensions i les característiques de qualitat? L'objectiu és entrenar i comparar diferents models de regressió, estudiar on cometen més errors i seleccionar el model amb el menor error absolut mitjà (MAE) en validació creuada.

La variable objectiu és `price`, expressada en dòlars americans segons la descripció de la font. Les variables d'entrada són `carat`, `cut`, `color`, `clarity`, `depth`, `table`, `x`, `y` i `z`.

## Dades

Fem servir el conjunt de dades **Diamonds** de Kaggle: [Kaggle - Diamonds](https://www.kaggle.com/datasets/shivam2503/diamonds), basat en el conjunt `diamonds` de la llibreria `ggplot2`. El fitxer `diamonds.csv` s'inclou al repositori perquè és prou petit per distribuir-lo directament.

El CSV conté **53.940 observacions i 10 columnes**. Cada fila representa un diamant. La columna `Unnamed: 0` és un identificador de la fila original: es conserva per localitzar observacions, però no s'utilitza com a variable predictora.

La variable `price` va de **326 a 18.823 dòlars**. La mediana és de **2.401 dòlars** i la mitjana és de **3.932,8 dòlars**, cosa que indica una distribució asimètrica cap a la dreta, amb molts diamants de preu baix i una cua de diamants cars.

### Revisió de la qualitat de les dades

- Inicialment no hi ha valors nuls.
- S'hi detecten **146 files duplicades** després de retirar l'identificador. Es mantenen al conjunt de dades en l'anàlisi actual.
- Es detecten **23 files amb alguna dimensió (`x`, `y` o `z`) sospitosa**, amb **38 cel·les** afectades: valors iguals o inferiors a zero, o superiors a 20. No s'eliminen les files; aquestes mesures es converteixen en valors absents i s'imputen dins del `Pipeline`.
- Hi ha **53.595 perfils diferents** de variables d'entrada. D'aquests, **340 perfils** apareixen més d'una vegada i agrupen **685 files**. Els grups es creen a partir de `X`, sense utilitzar `price`.

## Exploració de les dades

A més de revisar els tipus de variables, els valors absents, els duplicats i les distribucions de les variables categòriques, el notebook incorpora una anàlisi gràfica de les relacions entre els atributs i el preu.

### Correlacions numèriques

Es calculen i es representen les correlacions de **Pearson** i **Spearman** amb mapes de calor, utilitzant el conjunt de desenvolupament. Les correlacions amb `price` són:

| Variable | Pearson | Spearman |
|---|---:|---:|
| `carat` | 0,921 | 0,963 |
| `y` | 0,889 | 0,963 |
| `x` | 0,887 | 0,963 |
| `z` | 0,882 | 0,959 |
| `table` | 0,126 | 0,171 |
| `depth` | -0,010 | 0,010 |

`carat`, `x`, `y` i `z` estan molt correlacionades entre elles (aproximadament entre 0,98 i 1,00), perquè descriuen aspectes relacionats amb la mida del diamant. Per tant, aporten informació parcialment redundant. `depth` presenta una correlació lineal pràcticament nul·la amb el preu i `table` una correlació feble.

### Relació entre `price` i `carat`

Els gràfics de dispersió en escala original i log-log mostren que la relació entre el pes i el preu no és lineal. Una recta sobre l'escala original obté un R² de **0,848**, mentre que l'ajust entre `log(price)` i `log(carat)` obté un R² de **0,933**. El pendent log-log és aproximadament **1,68**, de manera que la relació observada s'aproxima a una llei de potències: `price` creix aproximadament com `carat^1,68`.

També s'inclouen diagrames de caixa del preu segons `cut`, `color` i `clarity`. La interpretació té en compte que les categories de millor qualitat no necessàriament mostren un preu mitjà més alt quan s'observen aïlladament, perquè la mida (`carat`) també varia entre categories.

## Metodologia

### Partició i validació

- **Partició:** aproximadament un 80% de desenvolupament i un 20% de test amb `GroupShuffleSplit` i llavor aleatòria `42`.
- **Mida de les particions:** 43.165 observacions de desenvolupament i 10.775 de test.
- **Agrupació:** les files amb el mateix perfil de variables d'entrada (`X`) es mantenen dins de la mateixa partició. Així s'evita que un perfil repetit aparegui tant a desenvolupament com a test.
- **Validació creuada:** s'utilitza `GroupKFold` amb tres folds sobre el conjunt de desenvolupament. Els perfils repetits tampoc no es reparteixen entre entrenament i validació dins de cada fold.

### Pretractament

El pretractament s'inclou dins de `Pipeline`, de manera que s'ajusta només amb les dades d'entrenament de cada fold:

- **Variables numèriques:** imputació dels valors absents amb la mediana.
- **Variables categòriques:** imputació amb la moda i codificació amb `OneHotEncoder`.
- **Dimensions sospitoses:** els valors no plausibles de `x`, `y` i `z` es converteixen en absents abans de la imputació, sense eliminar les files.
- **Escalat:** `StandardScaler` s'aplica als models SGD i KNN, que el necessiten; no s'aplica als models basats en arbres.

### Mètrica

La mètrica principal per comparar i seleccionar els models és el **MAE** (*Mean Absolute Error*). S'expressa en dòlars i indica l'error absolut mitjà de les prediccions, de manera que és fàcil d'interpretar. També es calculen el **RMSE** i el **R²** per a l'avaluació al test.

### Models comparats

Es comparen quatre models amb cerca d'hiperparàmetres mitjançant `GridSearchCV`, utilitzant el mateix esquema de validació creuada agrupada:

1. **SGD lineal + L2** (`SGDRegressor`): model lineal entrenat amb descens del gradient i penalització L2.
2. **Arbre de decisió** (`DecisionTreeRegressor`): model no lineal que permet capturar divisions i interaccions entre variables.
3. **KNN** (`KNeighborsRegressor`): regressió basada en els veïns més propers; per això s'aplica escalat.
4. **Random Forest** (`RandomForestRegressor`): conjunt d'arbres de decisió que combina les seves prediccions.

També s'inclouen dues referències sense cerca d'hiperparàmetres: una **baseline** amb `DummyRegressor` que prediu la mediana del preu del conjunt d'entrenament i una **regressió lineal clàssica**.

## Resultats principals

### Validació creuada

Els resultats següents corresponen a la validació creuada agrupada amb tres folds. La desviació entre folds ajuda a valorar l'estabilitat del MAE.

| Model | MAE de validació | Desviació entre folds |
|---|---:|---:|
| Random Forest (25 arbres) | **283,13** | 0,93 |
| Arbre de decisió | 327,77 | 0,85 |
| KNN | 350,01 | 1,70 |
| SGD lineal + L2 | 737,99 | 2,14 |
| Regressió lineal (referència) | 738,31 | 2,33 |
| Baseline: mediana del preu | 2.806,25 | 3,64 |

El model seleccionat és **Random Forest**, perquè obté el menor MAE de validació entre els quatre models ajustats. Les configuracions seleccionades són:

- **SGD lineal + L2:** `alpha=0.0001`, `eta0=0.001`.
- **Arbre de decisió:** `max_depth=None`, `min_samples_leaf=10`.
- **KNN:** `n_neighbors=5`, distància Manhattan (`p=1`).
- **Random Forest:** `max_depth=None`, `min_samples_leaf=3`.

La cerca del Random Forest s'ha fet amb **25 arbres** per reduir el temps de càlcul. Després, el model final s'ha reentrenat amb **150 arbres** sobre tot el conjunt de desenvolupament. Aquesta diferència es manté com una limitació de la configuració actual: per fer la comparació estrictament homogènia, es podria incloure `n_estimators` a la cerca o utilitzar el mateix nombre d'arbres en tots dos processos.

La comparació dels models també es representa amb un gràfic de barres del MAE de validació i la desviació entre folds. La baseline de la mediana obté un MAE de 2.806,25 dòlars, mentre que Random Forest el redueix fins a 283,13 dòlars.

### Avaluació al test

El Random Forest final, reentrenat amb les 43.165 observacions de desenvolupament, obté en les 10.775 observacions de test:

- **MAE:** 273,13 dòlars.
- **RMSE:** 550,95 dòlars.
- **R²:** 0,9811.

El notebook també calcula, amb finalitat descriptiva, les mètriques de test dels altres tres models ajustats:

| Model | MAE test | RMSE test | R² test |
|---|---:|---:|---:|
| Random Forest | **273,13** | **550,95** | **0,9811** |
| Arbre de decisió | 322,28 | 629,24 | 0,9753 |
| KNN | 343,89 | 684,53 | 0,9708 |
| SGD lineal + L2 | 732,77 | 1.111,85 | 0,9230 |

La selecció del model s'ha fet a partir del MAE de validació creuada, abans de consultar aquestes mètriques de test. Els resultats de test no s'utilitzen per ajustar els hiperparàmetres.

## Anàlisi de l'error i importància de variables

L'anàlisi dels residus mostra que el Random Forest captura millor la relació no lineal entre el pes i el preu que el model lineal SGD. Tot i així, la dispersió dels errors augmenta amb el preu i, per sobre dels 15.000 dòlars, s'observa una tendència a infraestimar alguns diamants cars.

En el test, per al Random Forest:

- La mediana de l'error absolut és de **99 dòlars**.
- El 90% de les observacions té un error absolut inferior a **701 dòlars**.
- L'1% d'errors més grans supera els **2.414 dòlars**.
- L'error absolut màxim és de **6.384 dòlars**.
- Aproximadament el 78% de les observacions té un error relatiu inferior al 10% del preu real.

L'error absolut creix amb el preu: passa de **40,53 dòlars** al quartil de preu més baix a **690,00 dòlars** al quartil més alt. En relació amb el preu mitjà de cada quartil, l'error és més estable, aproximadament entre el **5,9% i el 7,1%**. Segons els quartils de `carat`, el MAE passa de **44,36** a **693,23 dòlars**, amb errors relatius d'entre el **6,0% i el 7,4%**.

Els errors més grans es concentren en diamants pesants i cars. En alguns casos, el model infraestima diamants amb pesos rodons; en d'altres, sobreestima diamants grans amb determinades combinacions de color i claredat. Són hipòtesis descriptives a partir dels casos observats, no relacions causals demostrades.

La importància de variables del Random Forest, agregada per atribut original, és:

| Variable | Importància |
|---|---:|
| `carat` | 63,7% |
| `y` | 25,2% |
| `clarity` | 6,5% |
| `color` | 3,2% |
| `x` | 0,5% |
| `z` | 0,4% |
| `depth` | 0,2% |
| `cut` | 0,2% |
| `table` | 0,2% |

`carat` i `y` concentren gairebé el 89% de la importància. Com que `carat`, `x`, `y` i `z` estan molt correlacionades, aquest repartiment pot dependre de com el model distribueix la informació redundant entre les variables. La importància descriu l'ús que en fa el model i no s'ha d'interpretar com una relació causal.

## Cas d'ús, conclusions i limitacions

El Random Forest és el model amb menor MAE en validació creuada i obté un MAE de 273,13 dòlars en el test. Els models no lineals superen clarament els models lineals, fet coherent amb la relació no lineal observada entre `carat` i `price`.

El model pot servir com a **estimació orientativa** per obtenir un preu de referència o detectar anuncis que s'allunyen del preu esperat per a diamants amb característiques semblants. No és una taxació professional i no s'ha d'utilitzar per prendre decisions de compra, venda o assegurança sense una valoració independent.

Principals limitacions i possibles millores:

- Els resultats depenen d'una partició de desenvolupament/test amb llavor `42`, tot i que la comparació dels models utilitza tres folds de validació creuada agrupada.
- L'error absolut augmenta en els diamants més cars; es podria estudiar l'ajust del logaritme del preu o una mètrica d'error relatiu.
- Les variables de mida estan molt correlacionades; es podrien provar variables derivades, com el volum `x·y·z` o proporcions de les dimensions.
- Es podria calcular un interval de predicció, en lloc de proporcionar només una estimació puntual.
- La cerca del Random Forest s'ha fet amb 25 arbres i el model final en té 150.
- El conjunt de dades representa una font i una distribució concretes; els resultats poden no generalitzar a altres mercats o períodes.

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

## Declaració d'ús d'IA

Hem fet servir **Claude** (Anthropic) com a eina de suport puntual durant el projecte, per a:

- Consultar dubtes concrets de sintaxi de `pandas`, `matplotlib` i `scikit-learn` (per exemple, per formatar les gràfiques o ajustar paràmetres dels transformadors).
- Resoldre errors puntuals d'execució i avisos (*warnings*) durant la implementació.
- Revisar l'ortografia, la claredat i la redacció en català de les explicacions del notebook i del README.
- Verificar el format en Markdown de les taules i l'estructura general de la documentació.

Tot el plantejament, el codi, l'execució i l'anàlisi dels resultats han estat desenvolupats, revisats i validats per nosaltres.
