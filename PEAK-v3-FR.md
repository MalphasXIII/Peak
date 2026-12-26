# PEAK — Calibration du taux d’apprentissage des LoRA sous incertitude

**G. Biesse · 25 décembre 2026**

## Résumé

Quand le budget ne permet qu'un seul entraînement final, un score exceptionnel lors du balayage préliminaire peut induire en erreur. Inspirée de la mise au point des télescopes, la méthode PEAK encadre un sommet, ajuste la réponse en fonction du logarithme du taux d'apprentissage et vérifie une prévision consignée avant d'engager davantage de calcul.

À 404 125 cycles d'entraînement, deux adaptateurs LoRA ont amélioré l'acceptation simulée du premier jeton de 0,903 et 0,878 point de pourcentage (pp). Les deux prévisions s'écartaient de moins de 0,01 pp des résultats. Dans une simulation rétrospective fondée sur une cubique, le 95ᵉ centile du regret aux taux retenus était de 0,005 et 0,002 pp, contre 0,012 et 0,004 pp aux meilleurs points de la grille. Avec le bruit de référence, un ajustement sur cinq essais réduisait le regret en queue de distribution par rapport au meilleur de onze essais. Doubler le bruit inversait cette comparaison.

Sur un corpus agrandi de 23 %, les deux prévisions étaient trop hautes. Les écarts pour les rangs 8 et 32 étaient de 0,078 et 0,035 pp. Seul le second respectait la tolérance de 0,045 pp. L'étude porte sur un modèle, un jeu de développement réutilisé et, pour l'essentiel, une seule graine. À un million de cycles, les deux prévisions issues de trois essais respectent la tolérance. Réutiliser le gain de l'essai central aurait aussi réussi.

## Le coût d'un point supplémentaire
En astrophotographie, je caractérisais d'abord la courbe de mise au point avec trois poses par position. Si les branches étaient mal définies, j'ajoutais des poses. L'intersection des deux droites du V servait à vérifier la cohérence du sommet ajusté.

En photométrie, on enchaîne les filtres, par exemple en LRVB. La bande spectrale et l'épaisseur optique du filtre peuvent décaler le foyer. Le reste du train optique demeure en place et le ciel reste comparable sur une courte séquence, aux fluctuations près. À chaque changement de filtre, je prenais trois séries de trois photos, à trois positions, pour recaler l'interpolation à partir du FWHM (largeur à mi-hauteur des images stellaires). Je réglais ensuite le télescope au foyer calculé, puis je comparais le FWHM mesuré à cette position au FWHM théorique du train optique modélisé. Si le contrôle confirmait la prévision, je lançais l'acquisition.

Lorsque le filtre change après chaque image de trois à quatre minutes, le recalage doit prendre quelques secondes. En entraînement, un balayage peut prendre des heures. PEAK propose de caractériser la courbure et l'asymétrie de la réponse du MTP pour les rangs LoRA 8 et 32. Pour un nouveau corpus ou une autre tâche, trois taux serviraient à recalculer la position et la hauteur du sommet en conservant ces coefficients. Un quatrième entraînement contrôlerait le gain prédit. Le transfert à une autre tâche reste à tester.

[Figure — forecast](sources/figures-fr/forecast.pdf)

*Calibration initiale à 404 125 cycles. Les points pleins représentent les huit et onze observations utilisées pour l'ajustement. Les cercles vides indiquent les deux contrôles ultérieurs. Ces contrôles et une mesure tardive du rang 8 ont été exclus de l'ajustement. L'axe vertical commence au-dessus de zéro.*
## Expérience et grandeur d'intérêt

### Quel modèle est adapté ?
L'adaptation de faible rang (LoRA) [1] représente une mise à jour des poids par le produit de deux matrices de faible dimension. L'étude utilise le point de contrôle local Qwen4-35B-A3B-oQ3h-mtp avec le mélange de prédicteurs hétérogènes de PLOUF (MoHP) [2]. À la première position spéculative après l'ancrage, le mode 30 combine les scores de DFlash2 et de la couche native de prédiction multijetons (MTP) du modèle cible. La référence est le même mélange avec les poids MTP d'origine.

La configuration T adapte les projections d'attention, les transformations d'entrée et de mélange, le routage, les projections partagées des réseaux à propagation avant et le mélangeur final. Elle fige les experts routés, DFlash2, les plongements partagés, la tête de vocabulaire et le vérificateur cible. Pour une projection $W$, l'adaptation donne $W'=W+AB$, avec une dimension interne $r\in\{8,32\}$. Un des facteurs est initialisé à zéro, de sorte que la mise à jour effective initiale est nulle. Le rang est indépendant du nombre d'experts entraînés.

### Données et optimisation
Le corpus initial réunit quatre collections d'états enregistrés. Il contient 4 605 requêtes de 2 367 familles et 404 125 cycles de décodage admissibles. Le programme vérifie les identifiants des familles par rapport à un jeu réservé. L'évaluation comprend 124 familles de conversations distinctes et 10 461 cycles. Aucune famille d'évaluation n'a contribué aux gradients. Comme l'évaluation répétée a éclairé le choix du taux, ce jeu sert de jeu de développement.

L'entraînement utilise AdamW dans MLX, sans décroissance des poids. Chaque mise à jour agrège deux requêtes, normalise le gradient par leur nombre de cycles et borne sa norme globale à un. Le taux monte progressivement pendant environ 5 % des mises à jour, puis décroît selon un cosinus. Les taux indiqués sont les maxima de ce calendrier. Chaque contrôle à 404 125 cycles effectue un passage mélangé avec la graine 5403, soit 2 302 mises à jour complètes. La dernière requête non appariée est omise. La taille du corpus compte les cycles admissibles. Les points intermédiaire et final sont nommés e1 et e2.

### Perte d'entraînement et mesure en rejeu
Soit $p_i$ la distribution cible enregistrée et $q_i(\theta)$ la proposition mixte au premier jeton du cycle $i$. La liste de 16 entrées peut inclure jusqu'à deux candidats proposés uniquement par MTP. Leur identité reste fixe pendant le calcul du gradient. La perte est le complément du recouvrement moyen.
$$
 \mathcal L(\theta)=1-\frac{1}{N}\sum_{i=1}^{N}\sum_v\min\{p_i(v),q_i(v;\theta)\}.
$$
L'évaluation reprend le nombre de tentatives enregistré à la première position. Pour chaque cycle, le rejeu simule 24 ordres de candidats sans remise avec des tirages de Gumbel communs. Après un rejet, il actualise le résidu de la distribution cible et retire le candidat rejeté. Soit $\widehat A_i$ la probabilité estimée d'accepter un premier jeton dans le nombre de tentatives autorisé. Le gain publié est donné par l'équation suivante.
$$
 G(\theta)=\frac{100}{10,461}\sum_i\left[\widehat A_i(\theta)-\widehat A_i(0)\right]\quad\text{pp}.
$$
Le taux d'acceptation de référence était de 81,67 % en rejeu, contre 81,89 % sur les trajectoires enregistrées. Cet écart de 0,22 pp rappelle que le rejeu approxime l'exécution. Il ne peut pas actualiser les contextes futurs qu'aurait induits l'acceptation d'un autre jeton.

## De la mise au point au choix du taux d'apprentissage
### Ce que nous reprenons du télescope
Dans une courbe de mise au point idéalement symétrique, une défocalisation égale de part et d'autre du plan focal produit un flou comparable. En pratique, les branches peuvent différer. L'autofocus de N.I.N.A. [3] recueille des observations des deux côtés, peut moyenner l'intersection de deux tendances avec le minimum d'une parabole et compare une pose finale à la pose initiale. Il fournit le précédent géométrique de notre méthode.

Nous cherchons un taux qui limite le risque de perdre en acceptation du premier jeton. L'intersection des deux branches sert à contrôler la cohérence du sommet lissé. Le contrôle vérifie si le gain au taux choisi correspond à la prévision consignée. Sur un plateau, plusieurs taux peuvent satisfaire ce critère. Cette mesure évalue la hauteur en un point et ne localise pas le maximum.

Il m'arrivait souvent de quitter la meilleure position observée pour rejoindre le foyer estimé par la courbe. Une mesure favorable pouvait devoir sa valeur à un instant de calme atmosphérique. Le foyer calculé s'appuyait sur toutes les poses et un petit écart autour de lui coûtait peu en netteté.

**Les quatre décisions.** Probe, explorer plusieurs taux. Extend, prolonger le côté mal défini. Assess, confronter le sommet aux autres ajustements et à un nouvel essai. Keep, retenir le taux si le gain observé concorde avec la prévision.

### Quelle courbe ajuster ?
Bjorck et al. [5] ajustent une quadratique en logarithme du taux pour chaque budget de jetons et étudient comment le taux qui minimise la perte varie avec la durée d'entraînement. Nous partons de cette approche et ajustons également une droite par branche. Nous comparons leur intersection au sommet de la quadratique. Les estimations partagent les mêmes mesures et renseignent sur la sensibilité au modèle d'ajustement.

Z. Yang et al. [6] ajustent des cubiques en logarithme du taux et quantifient l'incertitude par rééchantillonnage des paires. Ils signalent un biais possible près des limites du balayage. PEAK prolonge la branche mal résolue avant de retenir un sommet. Une intersection nette facilite la lecture du V. L'effet sur l'erreur à budget constant reste à comparer. Nos perturbations diffèrent d'un rééchantillonnage des paires observées.

### Que peut-on transférer ?
Chen, Villar et Hayou [4] distinguent les configurations où le taux reste à peu près invariant avec le rang de celles où il décroît en proportion inverse. Nous calibrons chaque rang séparément. Le rang fixe la dimension de la mise à jour. La précision numérique intervient ensuite lors de la fusion et de l'arrondi.

G. Yang et al. [7] transfèrent des hyperparamètres entre tailles de modèles sous une paramétrisation particulière. Wistuba et Grabocka [8] apprennent un modèle de réponse partagé qui s'adapte en quelques observations. Nous cherchons à réutiliser seulement deux coefficients d'une courbe antérieure, au même rang, lorsque le corpus change.

### Que confirme un nouvel essai ?
La confirmation au réglage choisi est une pratique courante des plans d'expériences [9]. Un essai par rang vérifie la prévision pour cet essai. Le manuel du NIST recommande au moins trois répétitions pour estimer la variabilité au réglage choisi. Les deux contrôles réalisés et l'expérience répétée proposée ont donc des objectifs distincts.

## Calibration initiale avec PEAK

### Encadrer le sommet

Pour le balayage initial, $x=\ln\eta$, où $\eta$ est le taux maximal du calendrier d'apprentissage. Des distances égales en $x$ correspondent à des rapports égaux entre les taux. Nous cherchons une montée et une descente nettes. Nous prolongeons le côté incertain jusqu'à obtenir deux droites de pentes opposées dont l'intersection se situe dans l'intervalle échantillonné. La campagne initiale jugeait visuellement de la nécessité de prolonger.

À 14 h 57, les premiers ajustements groupés suggéraient des taux de 240 et 100 millionièmes pour les rangs 8 et 32. Ils mélangeaient plusieurs tailles de corpus. Nous avons ensuite limité l'ajustement principal à 404 125 cycles. Le bras lent du rang 32 restait trop plat. À 17, 11 et 5 millionièmes, les gains étaient de 0,815, 0,779 et 0,714 pp. Le dernier essai a donné une descente nette. Ces choix étaient adaptatifs. Seuls les contrôles finaux ont utilisé une prévision figée.

### Trois courbes pour un choix
Nous comparons une quadratique concave, deux droites qui se rejoignent en un maximum (un V inversé) et une cubique. En posant $z=x-\bar x$, le prédicteur final s'écrit comme suit.
$$
 f(x)=\beta_0+\beta_1z+\beta_2z^2+\beta_3z^3,\qquad
 \widehat\eta=\exp\left(\arg\max_{x\in[x_{\min},x_{\max}]}f(x)\right).
$$
La cubique autorise des courbures différentes de part et d'autre du sommet. La recherche se borne à la plage observée pour écarter les maxima artificiels créés par l'extrapolation du polynôme. Nous avons arrondi le taux à deux chiffres significatifs et évalué la courbe figée à ce taux.
[Figure — models](sources/figures-fr/models.pdf)

*Comparaison à 404 125 cycles. Les abscisses donnent les taux en millionièmes sur une échelle logarithmique. Les ordonnées donnent le gain d'acceptation en pp. Le segment relie les sommets de la quadratique et du V. Le cercle vide marque leur milieu, calculé indépendamment de la forme cubique.*

### Correction méthodologique
J'ai d'abord attribué au bruit l'écart entre la parabole et les tendances, avant de reconnaître que les pentes pouvaient différer de part et d'autre du sommet. Cela m'a conduit à envisager trop vite la régression de Deming [10]. Nous conservons la cubique orthogonale pour reproduire les prévisions. Le tableau 3 la compare à la cubique verticale. La réduction de l'incertitude reste à démontrer.

**Choix du sommet.** Les maxima de la quadratique et du V étaient à 121 et 238 millionièmes pour le rang 8, et à 48 et 99 pour le rang 32. Les milieux en échelle logarithmique donnaient 170 et 69 millionièmes. La cubique plaçait les deux sommets plus bas. Les taux cubiques arrondis ont été consignés avant les contrôles. L'analyse de risque de la section 6 a été ajoutée ensuite.
## Contrôles prospectifs
### Prévision horodatée
Le 25 décembre à 17 h 20 min 36 s, nous avons consigné les taux et gains attendus. L'erreur absolue devait être inférieure ou égale à 0,045 pp. Les évaluations finales avant export ont été enregistrées à 17 h 32 min 08 s et à 17 h 43 min 53 s, puis reportées dans le fichier de prévision. Il s'agissait d'un contrôle prospectif interne, sans préenregistrement externe.
**Tableau 1.** Prévisions figées et résultats du rejeu. Les taux sont les maxima du calendrier. Les erreurs utilisent les prévisions enregistrées avant l'arrondi à trois décimales. Gains et erreurs en pp.

| Rang | Taux | Prévu | Observé | Erreur signée | IC à 95% du gain |
| --- | --- | --- | --- | --- | --- |
| 8 | 0,000150 | 0,89753 | 0,903 | $+0,00547$ | $[0,701,1,108]$ |
| 32 | 0,000062 | 0,87058 | 0,878 | $+0,00742$ | $[0,676,1,082]$ |

Les deux contrôles respectent la tolérance. Les intervalles de gain proviennent de 5 000 rééchantillonnages avec remise des familles de conversations, en conservant tous les cycles de chaque famille et en recalculant la moyenne pondérée par cycle. Ils sont conditionnels aux poids entraînés et aux taux retenus. Les erreurs de prévision sont bien plus petites que l'incertitude sur le gain de chaque adaptateur par rapport au mélange d'origine.

### Pourquoi lisser le meilleur score ?
Les meilleurs scores du balayage étaient de 0,899 pp à 170 millionièmes et de 0,879 pp à 55 millionièmes. Pris comme prévisions, ils donnent des erreurs absolues plus faibles que la cubique, de 0,004 et 0,001 pp. Sur une réponse plate, le contrôle vérifie la plausibilité du gain à un taux donné. Il ne départage pas les méthodes d'interpolation.

Nous avons simulé 20 000 balayages bruités autour des cubiques verticales aux taux observés. Avec un écart-type par essai de 0,0202 pp [0,011 à 0,075], la meilleure observation surestimait son gain sous-jacent dans 77 % et 91 % des balayages, avec un biais moyen de 0,013 et 0,020 pp. Les cubiques réajustées sur les 4 000 premières simulations surestimaient en moyenne la courbe génératrice à leur sommet de 0,002 et 0,001 pp. Cette simulation illustre le biais de sélection sous les hypothèses retenues. Elle ne permet pas de l'attribuer à un essai précis.

### Effet de l'export
[Figure — controls](sources/figures-fr/controls.pdf)

*Gains en rejeu en pp et intervalles obtenus par rééchantillonnage des familles. Les points pleins utilisent les poids adaptés avant export. Les points vides utilisent les mises à jour fusionnées et arrondies aux formats d'origine.*

Parmi les essais antérieurs aux contrôles, les meilleurs gains après export étaient de 0,790 pp à 170 millionièmes et de 0,777 pp à 110 millionièmes. Aux taux retenus, ils sont de 0,755 et 0,792 pp. L'écart au meilleur export observé vaut donc $-0,035$ pp au rang 8 et $+0,015$ pp au rang 32.

Les cubiques verticales réajustées aux valeurs exportées situent les sommets à 129 [105 à 172] et 75 [64 à 85] millionièmes sur 1 500 perturbations. Aux taux retenus, elles donnent 0,775 et 0,774 pp, contre 0,771 et 0,766 aux taux des meilleurs exports observés. Le lissage inverse l'ordre au rang 8. Des répétitions permettraient de trancher. Les pertes moyennes à l'export sur les grilles étaient de 0,102 et 0,111 pp, avec des écarts-types de 0,050 et 0,042 pp.
## Stabilité du taux retenu
### Prédire entre les taux mesurés
Nous avons retiré successivement chaque taux intérieur, réajusté les courbes et prédit le gain omis. Garder les extrémités limite le test à l'interpolation. Dans ce test, le V explore 150 points de rupture par moindres carrés verticaux. Le diagnostic du milieu utilise un ajustement orthogonal. Nous gardons ces deux procédures pour reproduire la campagne.
**Tableau 2.** Racine de l'erreur quadratique moyenne de prévision, en pp. L'instantané de 16 h 38 précède les deux taux les plus bas du rang 32. Les lignes finales utilisent les observations disponibles avant chaque contrôle.

| Balayage | Points masqués | Quadratique | Cubique | V inversé |
| --- | --- | --- | --- | --- |
| Rang 32, 16:38 | 7 | 0,0199 | 0,0192 | 0,0386 |
| Rang 8, final | 6 | 0,0287 | 0,0249 | 0,0239 |
| Rang 32, final | 9 | 0,0177 | 0,0167 | 0,0416 |

Le V donne l'erreur la plus faible au rang 8 et la plus forte au rang 32. Dans les deux balayages finaux, la cubique reste à moins de 0,001 pp du meilleur modèle. Les écarts sont faibles et les partitions partagent la plupart de leurs observations.

### Incertitude sur le taux et sensibilité aux essais
Les différences entre trois paires d'essais répétés sont de 0,020, $-0,041$ et 0,019 pp. Avec des fluctuations indépendantes et de variance égale, l'écart-type par essai est estimé par $(\sum_j d_j^2/6)^{1/2}$, soit 0,0202 pp. Sous bruit gaussien, l'intervalle à 95 % est de 0,011 à 0,075 pp avec trois degrés de liberté. Pour chaque rang, nous avons perturbé les gains observés par du bruit gaussien indépendant puis réajusté la cubique 250 fois. L'écart-type était le maximum entre l'estimation des répétitions et l'écart-type résiduel vertical $(\mathrm{SSE}/(n-4))^{1/2}$, qui valait 0,0230 et 0,0183 pp.
**Tableau 3.** Sommets estimés en millionièmes. La dernière colonne donne les 95 % centraux des sommets perturbés. L'intervalle de retrait est obtenu en omettant successivement chaque observation intérieure.

| Rang | Cubique | Cubique verticale | Milieu | Plage après retrait | Plage perturbée |
| --- | --- | --- | --- | --- | --- |
| 8 | 151,9 | 142,3 | 169,9 | 141,6--164,8 | 116,9--189,3 |
| 32 | 61,6 | 61,8 | 69,3 | 59,1--63,0 | 50,2--73,6 |

Ces plages dépendent du modèle de bruit. Elles omettent l'erreur systématique liée à la famille de courbes, à l'échantillonnage adaptatif et à la réutilisation des conversations. Un diagnostic antérieur, archivé avec les prévisions, donnait 110 à 183 et 52 à 78 millionièmes avec 80 perturbations à 0,025 pp. Le critère de réussite a été fixé séparément.

### S'écarter du sommet au rang 8
À 404 125 cycles, quadrupler le taux du rang 8 fait passer le gain de 0,903 à 0,609 pp. Le diviser par 3,75 le ramène à 0,811 pp. Les pertes de 0,294 et 0,092 pp suggèrent un coût plus élevé du côté rapide. Les distances sont approximativement symétriques sur l'échelle logarithmique. La comparaison porte sur un adaptateur et un calendrier.

### Quel écart au sommet peut-on attendre ?
Soit $f_j(x)$ une courbe plausible sur l'intervalle de recherche initial $I$. Au logarithme de taux $x$, le regret est la perte de gain d'acceptation par rapport au sommet de cette courbe.
$$
 R_j(x)=\max_{u\in I} f_j(u)-f_j(x).
$$
Nous donnons la moyenne et le 95ᵉ centile du regret. Ce centile est le seuil dépassé dans les 5 % de simulations les plus défavorables. La moyenne de ces pertes serait une autre mesure. Les deux statistiques excluent l'écart aléatoire d'un futur entraînement à sa courbe de réponse.

Pour chaque balayage initial, nous avons ajusté une cubique verticale puis généré 4 000 nouvelles courbes en ajoutant aux valeurs ajustées des erreurs gaussiennes indépendantes et en recommençant l'ajustement. L'écart-type était le maximum entre l'écart-type résiduel et 0,0202 pp. L'intervalle à 95 % de l'estimation par répétitions est de 0,011 à 0,075 pp. Chaque courbe a été évaluée sur 600 taux espacés régulièrement en logarithme. Cette analyse rétrospective réutilise le balayage qui a servi au choix. Le sommet orthogonal avait été retenu avant ce calcul.

[Figure — risk](sources/figures-fr/risk.pdf)

*Regret simulé en pp selon le taux en millionièmes, en échelle logarithmique. Le trait pointillé marque le taux retenu. Le graphique utilise 3 000 autres réajustements sur 400 points de grille. L'axe vertical est limité pour montrer le voisinage du sommet.*

**Tableau 4.** Regret conditionnel en pp. Le meilleur essai de la grille est celui qui a donné le plus haut score avant contrôle. La dernière ligne de chaque groupe minimise la moyenne simulée sur la grille numérique.

| Rang | Choix | $10^6\eta$ | Moyenne | 95e centile |
| --- | --- | --- | --- | --- |
| 8 | Retenu | 150 | 0,0014 | 0,0053 |
|  | Meilleur de la grille | 170 | 0,0043 | 0,0122 |
|  | Moyenne simulée minimale | 142 | 0,0011 | 0,0043 |
| 32 | Retenu | 62 | 0,0005 | 0,0019 |
|  | Meilleur de la grille | 55 | 0,0012 | 0,0039 |
|  | Moyenne simulée minimale | 62 | 0,0005 | 0,0019 |

Le 95ᵉ centile simulé est inférieur à 0,045 pp sur une plage étendue, environ 77 à 233 millionièmes au rang 8 et 28 à 125 au rang 32. La tolérance de prévision sert ici de repère. Les deux meilleurs essais de grille sont dans ces plages. Les faibles écarts simulés donnent peu de raisons d'imposer un seul réglage.

### Apport de l'ajustement à budget égal
Pour chaque rang et budget $n$, nous avons placé $n$ essais régulièrement espacés en logarithme dans la plage initiale, avec un décalage commun uniforme sur un pas de grille. Nous avons ajouté des erreurs gaussiennes indépendantes de 0,0202 pp autour de la cubique verticale initiale. Cette échelle est incertaine [0,011 à 0,075]. Sur 4 000 simulations par budget, nous avons comparé le score le plus haut aux sommets ajustés sur les mêmes essais. Les choix ajustés étaient bornés à l'intervalle échantillonné. Le regret se mesure par rapport au sommet sans bruit sur la plage initiale entière.
[Figure — budget](sources/figures-fr/budget.pdf)

*95ᵉ centile simulé du regret en pp selon le nombre d'essais. Les ajustements utilisent les résidus verticaux. La série cubique commence à cinq essais. Le nombre d'essais exclut la confirmation et les prolongements de la plage initiale.*

**Tableau 5.** Sensibilité à la forme et au bruit. Les valeurs sont des 95ᵉ centiles simulés du regret en pp. Les deux derniers scénarios de chaque rang utilisent 2 500 simulations par condition.

| Rang | Réponse et bruit | Meilleur sur 5 | Meilleur sur 11 | Quadratique, 5 | Cubique, 5 |
| --- | --- | --- | --- | --- | --- |
| 8 | Cubique, 0,0202 | 0,0295 | 0,0229 | 0,0081 | 0,0107 |
|  | V inversé, 0,020 | 0,0491 | 0,0383 | 0,0432 | 0,0340 |
|  | Cubique, 0,040 | 0,0530 | 0,0449 | 0,0263 | 0,0480 |
| 32 | Cubique, 0,0202 | 0,0297 | 0,0243 | 0,0106 | 0,0074 |
|  | V inversé, 0,020 | 0,0465 | 0,0388 | 0,0509 | 0,0340 |
|  | Cubique, 0,040 | 0,0566 | 0,0428 | 0,0467 | 0,0462 |

Avec la cubique de référence, l'ajustement sur cinq essais réduisait le regret en queue par rapport au meilleur de onze. À cinq essais, la cubique réduisait le regret moyen de seulement 0,0045 pp au rang 8 et de 0,0060 pp au rang 32 par rapport au meilleur score observé. Au rang 8, la quadratique réduisait davantage le regret en queue que la cubique.

À 0,040 pp de bruit, la comparaison entre cinq et onze essais s'inversait pour les deux rangs. Avec un V inversé comme réponse, la cubique de rang 8 réduisait le regret en queue face au meilleur de cinq, tout en augmentant légèrement le regret moyen (0,0191 contre 0,0185 pp).

**Portée de la comparaison.** La campagne initiale a utilisé huit et onze points avant contrôle. Les cinq essais décrivent un scénario simulé. La comparaison porte sur des règles de sélection dans une plage donnée. Elle laisse de côté le coût de détermination de cette plage, l'intérêt de prolonger une branche et le coût complet de PEAK.

## Effet de la taille du corpus d'entraînement
[Figure — sweep](sources/figures-fr/sweep.pdf)

*Gains observés en pp selon le taux maximal en millionièmes. Les lignes relient les réglages mesurés à chaque taille. Les petits corpus ont quatre taux au rang 8 et trois au rang 32. Les lignes du corpus complet excluent les contrôles et la mesure tardive.*
Au rang 8 et au taux de 0,0006, le gain passe de 0,173 pp à 24 857 cycles à 0,609 pp à 404 125 cycles. À 0,0001, il passe de 0,616 à 0,871 pp. Le grand corpus réduit le coût du calendrier agressif. Les balayages des petits corpus sont trop clairsemés pour localiser cinq sommets cubiques de façon fiable et indépendante.

### Modèle descriptif selon la taille du corpus
Après les contrôles, nous avons ajusté les 50 observations initiales, y compris la mesure tardive, séparément par rang. Posons $L=\log_2(N/404,125)$ et $u=\ln\eta-a-bL$. La réponse suit le modèle ci-dessous.
$$
 g=c+dL+\exp\{\mathrm{clip}(kL,-3,3)\}\big(-|e|u^2+f u^3\big).
$$
Le sommet local en $u=0$ se déplace d'un facteur $\exp(b)$ par doublement. Nous minimisons les résidus quadratiques en unités de 0,022 pp avec la pénalité $(b/0.30)^2+(k/0.50)^2$, qui favorise une dérive limitée. Nous réajustons 300 perturbations gaussiennes des valeurs ajustées, avec des écarts-types résiduels de 0,049 et 0,026 pp.
[Figure — depth](sources/figures-fr/depth.pdf)

*Taux issus de l'ajustement conjoint et plages centrales à 95 % des perturbations. Le trait vertical indique le plus grand corpus inclus dans cet ajustement. Les prolongements en tirets sont extrapolés.*
Les multiplicateurs estimés par doublement valent 0,982 [0,876 à 1,074] et 1,021 [0,934 à 1,298]. Les deux intervalles incluent un et autorisent une dérive notable, surtout au rang 32. À 404 125 cycles, les taux ajustés valent 150,2 et 64,5 millionièmes. Ces estimations rétrospectives utilisent davantage d'information que les prévisions figées à une taille donnée.

### Contrôle ultérieur à 498 478 cycles
Le corpus suivant ajoute 94 353 cycles admissibles (23,3 %) et atteint 4 772 requêtes issues de 2 534 familles. Nous avons conservé les deux taux et le jeu d'évaluation. Les gains mesurés ont été extrapolés à l'aide des pentes d'ajustements avec et sans saturation. Les prévisions consignées étaient de 0,915 et 0,890 pp. La tolérance absolue reste de 0,045 pp comme au tableau 1.

**Tableau 6.** Prévisions sur le corpus agrandi et résultats du rejeu. Les gains et erreurs sont en pp. L'erreur compare la valeur avant export à la prévision.

| Rang | $10^6\eta$ | Prévision | Rejeu | Erreur | IC à 95% | Export |
| --- | --- | --- | --- | --- | --- | --- |
| 8 | 150 | 0,915 | 0,837 | $-0,078$ | [0,653, 1,025] | 0,740 |
| 32 | 62 | 0,890 | 0,855 | $-0,035$ | [0,666, 1,046] | 0,746 |

Les deux prévisions étaient trop hautes. Le rang 8 dépasse la tolérance. Le rang 32 la respecte. Par rapport aux contrôles à 404 125 cycles, les gains en rejeu reculent de 0,066 et 0,023 pp. L'ajout de cette tranche n'améliore aucun des deux scores observés. Les intervalles d'évaluation mesurent la variation entre familles pour les poids entraînés. Ils ne prédisent pas le résultat d'un nouvel entraînement.

**Chronologie.** Le 25 décembre, l'essai de rang 8 a commencé à 18 h 58 min 56 s. Son score intermédiaire de 0,790 pp a été consigné à 19 h 06 min 02 s. La prévision a été écrite à 19 h 07, avant le score final à 19 h 16 min 01 s. D'après les notes, le score intermédiaire n'avait pas été lu. Comme il était disponible, la prévision de rang 8 ne peut être traitée comme entièrement aveugle et antérieure à l'essai. Le rang 32 a démarré à 19 h 16 min 28 s et s'est terminé à 19 h 29 min 56 s, après la prévision.

### Hauteur et position du sommet
Un seul taux par rang a été essayé à cette taille. Une variation de hauteur, un déplacement du sommet, un changement de forme et la variabilité de l'entraînement peuvent tous influer sur cette observation. L'écart du rang 8 porte sur la prévision au taux retenu. L'effet qu'aurait eu un autre taux reste inconnu.

Les observations ne permettent pas de distinguer une graine défavorable d'une modification de la distribution des exemples. Des répétitions au même taux estimeraient la variabilité. Des essais de part et d'autre aideraient à repérer un déplacement du sommet. Les deux sont nécessaires avant d'attribuer l'écart aux données ajoutées.

Un train optique bien caractérisé aide à diagnostiquer une perte de netteté. Si le FWHM de référence au foyer est de 2,1 et que la mesure au foyer recalé donne 4 dans les mêmes unités, le seeing devient une cause plausible, pour autant que le train optique et les autres conditions d'acquisition soient stables. Refaire la mise au point ne corrigerait pas cette turbulence. De même, si trois essais retrouvent un sommet au même taux mais à un gain plus faible, un changement de taux a peu de chances de récupérer la perte, sous l'hypothèse que la forme se conserve.

**Décision avant un entraînement coûteux.** Si une prévision échoue, vérifier si le corpus, le protocole d'évaluation ou le format d'export a changé. Répéter le taux retenu si les ressources le permettent. Si l'écart persiste, explorer de nouveau les deux branches. La courbe ajustée au corpus précédent ne suffit pas à prévoir le nouveau gain.

## Principe du recalage en trois essais
### Quelles grandeurs réutiliser ?
Près d'un maximum intérieur, on peut recentrer une cubique sur son point stationnaire.
$$
 f(x)=H+s(x-\mu),\qquad s(z)=-az^2+bz^3,\quad a>0.
$$
Le logarithme du taux au maximum local est $\mu$, le gain correspondant est $H$, la dérivée seconde au sommet est $-2a$ et la dérivée troisième vaut $6b$. Aux décalages $\pm t$, la différence $f(\mu+t)-f(\mu-t)=2bt^3$ isole l'asymétrie. Si $b$ est négatif, la baisse est plus raide du côté rapide. Une cubique peut changer de sens loin du sommet. Ces coefficients s'interprètent localement.

**Tableau 7.** Formes de référence extraites des cubiques orthogonales avant contrôle. Les logarithmes sont naturels et les gains en pp. Les taux correspondent aux points stationnaires analytiques avant arrondi.

| Rang | $10^6\exp(\mu)$ | $H$ | $a$ | $b$ |
| --- | --- | --- | --- | --- |
| 8 | 151,96 | 0,89755 | 0,10396 | $-0,04206$ |
| 32 | 61,60 | 0,87060 | 0,05389 | $-0,01169$ |

### Estimer la position et la hauteur
Pour un nouveau corpus et un rang donné, nous maintenons provisoirement $a,b$ fixes. Pour trois couples observés $(x_i,y_i)$, posons $h_i(m)=y_i-s(x_i-m)$ et $\bar h(m)=\sum_i h_i(m)/3$. Les moindres carrés verticaux se ramènent à une recherche à une dimension.
$$
 \widehat\mu=\arg\min_{m\in[\min x_i,\max x_i]}
 \sum_{i=1}^{3}\big(h_i(m)-\bar h(m)\big)^2,\quad
 \widehat H=\bar h(\widehat\mu).
$$
Trois points laissent un seul degré de liberté résiduel pour un ajustement régulier à deux paramètres. Un petit résidu protège peu d'un changement de forme. Après avoir figé la prévision, nous réservons le quatrième essai à une mesure au taux $\exp(\widehat\mu)$.
En astrophotographie, trois positions servent à recaler la courbe sur les conditions du moment. La dilatation du télescope et le filtre peuvent déplacer le foyer. Le seeing modifie la netteté atteignable. Le recalage ajuste la position du minimum et le FWHM attendu à ce minimum. Moyenner trois photos par position atténue les fluctuations entre poses. De même, un nouveau corpus peut déplacer le meilleur taux et changer le gain atteignable. Trois essais estiment ces deux grandeurs avant de consigner la prévision du quatrième essai.

[Figure — workflow](sources/figures-fr/workflow.pdf)

*Recalage proposé. La forme conservée provient d'un balayage précédent au même rang. La quatrième observation contrôle le gain prédit. En cas d'échec, l'échantillonnage reprend.*
 Le coût direct idéal est de quatre essais de même coût, soit la moitié de huit et le tiers de douze. Ces chiffres supposent un recalage réussi. La comparaison complète doit inclure le balayage initial, les prolongements, les contrôles manqués et les règles de confirmation de chaque méthode.

## Test rétrospectif du transfert de forme
### Que permettent de tester les observations ?
Les balayages de rang 8 sur quatre corpus plus petits partagent les taux de 40, 100, 300 et 600 millionièmes. Nous avons repris la forme à 404 125 cycles, masqué tour à tour une observation par corpus, puis estimé la position et la hauteur sur les trois autres. Nous avons évalué 20 001 taux régulièrement espacés en logarithme entre les extrêmes conservés. Aucun maximum ne se trouvait à une borne.

L'analyse transfère la forme d'un grand corpus vers des corpus plus petits, dans le sens autorisé par les données disponibles. Un point masqué diffère généralement du sommet estimé. Aucun entraînement nouveau n'a eu lieu aux sommets recalés. Au rang 32, les balayages des petits corpus ont seulement trois observations et ne fournissent donc pas de quatrième point à masquer.

[Figure — transfer](sources/figures-fr/transfer.pdf)

*Erreurs de transfert au rang 8 en pp, calculées comme le gain prédit moins le gain observé. Chaque colonne indique un taux masqué en millionièmes. La bande ombrée représente la tolérance de référence de 0,045 pp. Les colonnes centrales testent l'interpolation, les colonnes externes l'extrapolation.*
**Tableau 8.** Erreur absolue moyenne en pp. Le comparateur simple conserve le taux du sommet et ajuste seulement la hauteur avec les trois mêmes observations. Les effectifs comptent les erreurs dans la tolérance.

| Paramètres réajustés | Erreur | Nombre | Erreur | Nombre |
| --- | --- | --- | --- | --- |
| Hauteur seule | 0,0605 | 3/8 | 0,1078 | 3/8 |
| Hauteur et position | 0,0684 | 3/8 | 0,1179 | 3/8 |

### Limites de l'hypothèse
Sur le plus petit corpus, masquer le taux le plus élevé donnait une prévision de 0,433 pp pour 0,173 pp observé. L'erreur correspondante passe de 0,260 à 0,097 pp sur le plus grand des quatre petits corpus. Le bras rapide change sensiblement. Même sur les points intérieurs, ajuster la position n'a pas réduit l'erreur absolue moyenne par rapport à un ajustement de la hauteur seule.

Les partitions partagent des observations et le diagnostic a été conçu après inspection des balayages. Les effectifs ne donnent pas une probabilité de réussite prospective. La stabilité apparente de la position du sommet ne suffit pas à justifier de figer les deux coefficients de forme sur toute la plage.

Avec un transfert exact de la forme et un bruit gaussien de 0,0202 pp [0,011 à 0,075], les 400 simulations donnaient en moyenne 7,4 prévisions intérieures sur huit dans la tolérance. À 0,040 pp, la moyenne tombait à 5,1 et 11 % des simulations donnaient trois réussites ou moins.
### Que se passe-t-il plus près du sommet ?
Chaque retrait intérieur au rang 8 conservait le taux de 600 millionièmes, quatre fois le taux retenu. Nous avons réalisé une comparaison a posteriori en écartant ce point rapide. Les trois taux disponibles étaient 40, 100 et 300 millionièmes au rang 8, et 40, 75 et 150 au rang 32. Ces ensembles sont globalement plus proches du sommet. Ils diffèrent du plan proposé à la moitié, au nominal et au double du taux. Ainsi, 40 est inférieur à la moitié du taux retenu au rang 8.

Sur chaque petit corpus, nous avons ajusté hauteur et position avec la forme de référence figée. Nous avons comparé la somme des résidus quadratiques à 1 500 simulations au sommet d'origine sous bruit gaussien indépendant de 0,0202 pp [0,011 à 0,075]. Nous avons répété le calcul avec la seule hauteur ajustable. Le bruit équivalent est l'échelle supposée multipliée par la racine du rapport entre la somme observée et sa moyenne simulée.
**Tableau 9.** Vérifications a posteriori des résidus. La dernière colonne compte les simulations dont la somme des résidus quadratiques atteint ou dépasse celle observée. Les degrés de liberté sont nominaux.

| Données | Position | ddl | Bruit équivalent (pp) | Dépassements |
| --- | --- | --- | --- | --- |
| Rang 8, trois taux | Libre | 4 | 0,027 | 184/1,500 |
| Rang 32, trois taux | Libre | 4 | 0,021 | 591/1,500 |
| Les deux, trois taux | Libre | 8 | 0,024 | 255/1,500 |
| Les deux, trois taux | Fixe | 16 | 0,032 | 1/1,500 |
| Rang 8, avec 600 | Libre | 8 | 0,061 | 0/1,500 |

Avec trois taux par corpus, les résidus groupés à position libre sont compatibles avec la simulation ($p_{\rm MC}\simeq0,17$). Il reste huit degrés de liberté résiduels. Les ajustements utilisent les points analysés, le sous-ensemble a été choisi a posteriori et le bruit est peu précisément estimé. La précision prédictive du transfert reste à vérifier.

### Quel est le coût d'un déplacement du sommet ?
Nous avons simulé 1 500 ajustements en trois points par déplacement, avec les taux proposés et la même échelle de bruit incertaine. Le tableau suppose un transfert exact des deux coefficients de forme. La perte est mesurée sur la réponse sans bruit et exclut le coût des essais.
**Tableau 10.** Regret moyen simulé en pp. Le facteur multiplie le taux d'apprentissage au sommet.

| Déplacement | Garder, rang 8 | Recaler, rang 8 | Garder, rang 32 | Recaler, rang 32 |
| --- | --- | --- | --- | --- |
| $\times 1$ | 0,0000 | 0,0011 | 0,0000 | 0,0021 |
| $\times 1,25$ | 0,0047 | 0,0021 | 0,0026 | 0,0025 |
| $\times 1,5$ | 0,0143 | 0,0028 | 0,0081 | 0,0023 |
| $\times 2$ | 0,0359 | 0,0024 | 0,0220 | 0,0019 |
| $\times 0,5$ | 0,0640 | 0,0002 | 0,0298 | 0,0006 |

Conserver le taux évite le bruit d'estimation quand le sommet reste en place. Le recalage aide pour les déplacements les plus grands présentés ici. La recherche est bornée à l'intervalle des essais, ce qui favorise l'estimateur lorsque le vrai sommet se trouve à une borne. Une modification de l'amplitude de la forme peut inverser les petits avantages.

## Discussion
### Quel taux pour un adaptateur de rang supérieur ?

Au taux initial commun de 0,000300, les gains étaient de 0,846 pp au rang 8 et de 0,657 pp au rang 32. Passer à 0,000075 au rang 32 a porté son gain à 0,864 pp et inversé le classement observé. Comparer les rangs à un taux unique peut masquer la performance de chacun.
Le rapport des taux retenus est de $150/62=2,42$ pour un rang multiplié par quatre. Une stricte proportionnalité inverse donnerait 37,5 millionièmes au rang 32 à partir du rang 8. Le taux testé le plus proche, 40 millionièmes, a donné 0,844 pp, soit 0,034 pp sous le contrôle. Chen et al. [4] décrivent une dépendance à la paramétrisation et à l'initialisation, dont la proportionnalité inverse est un régime possible. Deux rangs dans une seule implémentation ne suffisent pas à établir une loi d'échelle.

L'écart apparent entre les rangs passe de 0,189 pp au taux initial commun à 0,025 pp aux taux retenus. À titre indicatif, des fluctuations indépendantes de 0,0202 pp par essai donneraient un écart-type de 0,0285 pp pour la différence. Les contrôles partagent la graine et le jeu d'évaluation. Leur covariance est inconnue. La supériorité comme l'équivalence statistique d'un rang restent à établir.

### Réglages pour la prochaine expérience
Nous garderions 0,000150 et 0,000062 comme points de départ à un million de cycles. Le modèle conjoint projette 147 [90 à 202] et 66 [48 à 100] millionièmes. À dix millions, les plages s'élargissent à 60--254 et 38--236 millionièmes. Avant de s'engager à cette échelle, il faudrait mesurer de part et d'autre de chaque taux et élargir le balayage si le sommet reste mal encadré. L'ajustement conjoint utilise des corpus de 404 125 cycles au plus.

### Protocole établi avant le pilote
Les règles suivantes doivent être fixées avant l'entraînement. Chaque essai repart des poids MTP d'origine sur le corpus élargi. Reprendre un modèle déjà adapté constituerait une autre expérience.

1. Pour chaque rang, entraîner à la moitié, au nominal et au double du taux retenu. En millionièmes, prendre 75, 150 et 300 au rang 8 et 31, 62 et 124 au rang 32.
2. Figer les deux coefficients de forme du tableau 7. Ajuster la hauteur et la position selon la section 8. Consigner le taux obtenu et le gain attendu avant de lancer un quatrième essai à ce taux.
3. Exiger une erreur absolue d'au plus 0,045 pp et un gain mesuré au plus 0,045 pp sous celui de l'ancien taux sur le même nouveau corpus. Publier les échecs et refaire un balayage complet pour le rang concerné.

Le pilote coûte huit essais pour deux rangs, avant éventuelle reprise. Une graine ne permet pas d'établir la non-infériorité statistique. Sous fluctuations gaussiennes indépendantes de variance égale, une approximation normale unilatérale à 5 %, avec 80 % de puissance et une différence vraie nulle, suggère environ trois essais par taux à 0,020 pp de bruit et dix à 0,040 pp. Réestimer d'abord le bruit, puis évaluer sur de nouvelles familles et comparer les poids exportés. Imputer les contrôles manqués et les prolongements au coût de la méthode.

## Conclusion
PEAK rassemble des méthodes établies pour choisir un taux et soumettre ce choix à un contrôle. Les deux prévisions respectaient la tolérance à la taille de calibration. Sur le corpus agrandi, les deux étaient trop hautes et l'une dépassait la tolérance. Les avantages simulés dans les cas défavorables dépendent du bruit d'entraînement. Au million, les deux prévisions ont satisfait au critère. Le comparateur naïf aurait aussi réussi. Le bénéfice d'un changement de taux reste incertain.
## Recalage prospectif à 1 009 917 cycles
Le 26 décembre, nous avons exécuté le protocole à trois taux sur 1 009 917 cycles issus de 5 658 requêtes. Le démarrage se fait depuis le MTP d'origine. Le script trois\_points.sh utilise le rang demandé, la graine 5403 et un seul passage en mode relu. Les valeurs intermédiaire et finale sont deux points de contrôle de ce passage. Le taux central est repris du tour 6. Les deux coefficients de forme issus de la calibration à 404 125 cycles restent fixes.

Le jeu de réglage (124 conversations) sert à ajuster la hauteur et la position. Un autre jeu de 359 conversations, absent de l'apprentissage et du réglage du taux, sert à comparer les résultats. Plusieurs modèles avaient déjà été évalués sur ce dernier jeu. Il constitue donc une évaluation indépendante du réglage, avec des usages répétés au cours de la campagne.

**Tableau 12.** Gains en pp d'acceptation du premier jeton avant export. Les lignes en gras correspondent au quatrième entraînement.

| Rang | $10^6\eta$ | Réglage (124) | Jugement (359) |
| --- | --- | --- | --- |
| 8 | 75 | 0,839 | 0,885 |
| 8 | 150 | 0,856 | 0,918 |
| 8 | 300 | 0,818 | 0,897 |
| 8 | **157** | **0,886** | **0,928** |
| 32 | 31 | 0,828 | 0,895 |
| 32 | 62 | 0,872 | 0,916 |
| 32 | 124 | 0,867 | 0,930 |
| 32 | **87,3** | **0,896** | **0,932** |

Les prévisions de 0,869 et 0,875 pp ont été figées à 10 h 50 min 29 s et 11 h 15 min 19 s. Les erreurs, respectivement $+0,017$ et $+0,021$ pp, satisfont le seuil de 0,045 pp. Les deux gains au taux recalé satisfont aussi le second critère du pilote, qui autorisait au plus 0,045 pp de recul par rapport au taux central. Une prévision naïve réutilisant le score de l'essai central aurait donné des erreurs de 0,030 et 0,024 pp et aurait également réussi. Ce comparateur calculé après coup montre la faible capacité discriminante de la tolérance.

Sur les 359 conversations, le gain apparié sur le taux central vaut $+0,009$ pp [$-0,013$ à $+0,032$] au rang 8 et $+0,015$ pp [$-0,010$ à $+0,041$] au rang 32. Le rang 32 à 124 millionièmes était à 0,930 pp et le quatrième essai à 0,932 pp. Après export, sur le réglage, les valeurs recalées et centrales sont de 0,765 contre 0,751 pp au rang 8 et de 0,784 contre 0,787 pp au rang 32. Le pilote confirme la prédiction du gain dans la tolérance fixée. L'avantage du nouveau réglage et la localisation précise du maximum restent incertains.

## Effet du corpus et chronométrage
À taux fixe, l'évolution du gain dépend du jeu d'évaluation. Entre 404 125 et 1 009 917 cycles, le jeu de réglage indique $-0,026$ pp [$-0,074$ à $+0,022$]. Le jeu de jugement indique $+0,047$ pp [$+0,017$ à $+0,078$], en moyenne des deux rangs. Les gains de rang 8 et 32 sur ce dernier jeu passent respectivement de 0,855 et 0,885 à 0,918 et 0,916 pp. L'essentiel de la hausse observée arrive vers 500 000 cycles. Les intervalles par conversation sont conditionnels aux poids entraînés. Chaque taille n'a été évaluée qu'avec une graine d'entraînement.

**Tableau 13.** Duel moteur sur 388 questions nouvelles. Les adaptateurs du tour 6 utilisent les taux centraux. Le gain apparié utilise les rapports logarithmiques par question.

| MTP | tok/s | Jetons/cycle | ms/cycle | Gain apparié |
| --- | --- | --- | --- | --- |
| Original | 99,19 | 2,668 | 26,90 | Référence |
| Rang 8 | 100,04 | 2,695 | 26,94 | $+0,92 %$ |
| Rang 32 | 100,31 | 2,698 | 26,90 | $+1,14 %$ |

L'ordre des trois versions tourne entre les questions et la génération est plafonnée à 256 jetons. Les intervalles à 95 % du débit apparié valent [$-0,06 %$ à $+1,91 %$] et [$+0,22 %$ à $+2,04 %$]. L'écart entre rangs est de $+0,22 %$ [$-0,64 %$ à $+1,07 %$]. Le gain coïncide avec davantage de jetons par cycle et des durées de cycle proches. Le banc ne comporte pas de témoin A/A et n'évalue pas la qualité des textes. Les poids chronométrés diffèrent des poids obtenus au quatrième essai. Ces mesures renseignent sur l'intérêt du réentraînement du MTP à taux central.

**Traçabilité.** La mise à jour s'appuie sur les prévisions et évaluations de eval/trois/, le bilan du duel final et les journaux d'entraînement de la campagne. Les fenêtres d'incertitude du duel ont été calculées par 20 000 rééchantillonnages appariés des questions. Les séries selon la taille de corpus sont reprises du compte rendu du million de cycles. Le duel externe avec Splash ne sert pas à estimer l'effet propre du recalage.

## Interprétation et reproductibilité

**Portée des résultats.** Les tableaux 1 et 6 comparent les prévisions écrites aux modèles entraînés et évalués par rejeu. Les tableaux 4 et 5 décrivent le regret simulé. Le tableau 8 utilise des observations masquées. Le tableau 9 évalue les résidus sur les points ajustés, et le tableau 10 simule une dérive. La mesure porte sur l'acceptation du premier jeton.

**Géométrie.** La charge machine peut modifier le temps écoulé. Le taux programmé suit l'indice de l'étape d'optimisation, sans indice d'une erreur de mesure en abscisse. La régression classique de Deming suppose des erreurs sur les deux variables [10]. Les ajustements historiques utilisent une convention géométrique.
Nous minimisons la somme des distances au carré à une approximation linéaire par morceaux de chaque courbe. Nous multiplions l'axe horizontal par $\mathrm{range}(y)/\mathrm{range}(x)$ pour égaliser les étendues observées. Le taux au milieu est $\sqrt{\eta_Q\eta_V}$, puisque le segment est tracé en logarithme du taux. Sa hauteur est la moyenne des hauteurs aux deux sommets.
**Périmètre.** L'étude porte sur un point de contrôle, un jeu d'évaluation et principalement une graine. Les 124 familles d'évaluation sont absentes des mises à jour des poids et ont servi plusieurs fois au réglage. Une évaluation en conditions réelles doit mesurer les jetons par cycle, le temps par cycle et la qualité après export. Les premières positions enregistrées ne permettent pas de reconstruire les contextes futurs.

**Journal de recherche.** La calibration compte 50 observations. Deux essais supplémentaires à 498 478 cycles figurent dans la comparaison de suivi. La prévision précède les scores finaux. L'archive conserve la chronologie et la réserve liée au score intermédiaire du rang 8.
## Références

[1] E. J. Hu et al. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685). ICLR, 2022. arXiv:2106.09685.
[2] G.Biesse. [Mixture of Heterogeneous Predictors (MoHP)](https://github.com/MalphasXIII/MoHP---Mixture-of-Heterogenous-Predictors). Dépôt du projet PLOUF, 2026.
[3] Nighttime Imaging 'N' Astronomy. [Auto-Focus](https://nighttime-imaging.eu/docs/master/site/advanced/autofocus.html). N.I.N.A. documentation, option Parabolic + Trends.
[4] N. Chen, S. Villar and S. Hayou. [Learning Rate Scaling across LoRA Ranks and Transfer to Full Finetuning](https://arxiv.org/abs/2602.06204). arXiv:2602.06204, 2026.
[5] J. Bjorck, A. Benhaim, V. Chaudhary, F. Wei and X. Song. [Scaling Optimal LR Across Token Horizons](https://proceedings.iclr.cc/paper_files/paper/2025/file/cffa22c56c0df3b3edb1df8a9ad67804-Paper-Conference.pdf). ICLR, 2025.
[6] Z. Yang, H. Zhang, J. Xu and J. Zhang. [On the Nonlinearity of Learning Rate Scaling for LLM Training](https://arxiv.org/abs/2606.29158). arXiv:2606.29158, 2026. Voir en particulier la discussion sur les limites du balayage.
[7] G. Yang et al. [Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer](https://arxiv.org/abs/2203.03466). arXiv:2203.03466, 2022.
[8] M. Wistuba and J. Grabocka (2021). [Few-Shot Bayesian Optimization with Deep Kernel Surrogates](https://arxiv.org/abs/2101.07667). arXiv:2101.07667.
[9] NIST/SEMATECH. [How to confirm DOE results (confirmatory runs)](https://www.itl.nist.gov/div898/handbook/pri/section4/pri46.htm). e-Handbook of Statistical Methods, section 5.4.6.
[10] NIST. [Deming Fit, Deming Regression](https://www.itl.nist.gov/div898/software/dataplot/refman1/auxillar/demfit.htm). Manuel de référence Dataplot. Voir aussi [la documentation SciPy sur la régression orthogonale](https://docs.scipy.org/doc/scipy/reference/odr.html).}

## Balayage complet des taux d'apprentissage
**Tableau 11.** Les 50 gains en rejeu avant export, en pp par rapport au mélange sans adaptation. Les taux sont multipliés par $10^6$. Un tiret indique un réglage non mesuré. Les contrôles prospectifs sont en gras. L'obèle signale la mesure tardive évaluée à 18 h 11 et exclue du choix.

| $10^6\eta$ | 24 857 | 50 059 | 100 603 | 201 413 | 404 125 |
| --- | --- | --- | --- | --- | --- |
| Rang 8 |  |  |  |  |  |
| 20$^\dagger$ | -- | -- | -- | -- | 0,767 |
| 40 | 0,527 | 0,653 | 0,705 | 0,732 | 0,811 |
| 65 | -- | -- | -- | -- | 0,859 |
| 100 | 0,616 | 0,707 | 0,716 | 0,753 | 0,871 |
| **150** | -- | -- | -- | -- | \textbf{0,903} |
| 170 | -- | -- | -- | -- | 0,899 |
| 300 | 0,615 | 0,661 | 0,703 | 0,777 | 0,846 |
| 350 | -- | -- | -- | -- | 0,764 |
| 420 | -- | -- | -- | -- | 0,758 |
| 600 | 0,173 | 0,183 | 0,250 | 0,539 | 0,609 |
| Rang 32 |  |  |  |  |  |
| 5 | -- | -- | -- | -- | 0,714 |
| 11 | -- | -- | -- | -- | 0,779 |
| 17 | -- | -- | -- | -- | 0,815 |
| 25 | -- | -- | -- | -- | 0,834 |
| 40 | 0,619 | 0,709 | 0,700 | 0,792 | 0,844 |
| 55 | -- | -- | -- | -- | 0,879 |
| **62** | -- | -- | -- | -- | \textbf{0,878} |
| 75 | 0,651 | 0,657 | 0,751 | 0,794 | 0,864 |
| 110 | -- | -- | -- | -- | 0,847 |
| 150 | 0,542 | 0,567 | 0,736 | 0,768 | 0,821 |
| 210 | -- | -- | -- | -- | 0,795 |
| 300 | -- | -- | -- | -- | 0,657 |

### Reproduction numérique
Le calcul des distances à la cubique utilise 200 sommets de segments. Nous localisons le maximum sur 2 000 taux espacés régulièrement en logarithme dans la plage observée. Pour reproduire exactement les prévisions, nous interpolons les valeurs ajustées sur la grille auxiliaire de 160 points aux taux arrondis. Le modèle rétrospectif de taille inclut les deux contrôles et la mesure tardive. Le test de transfert les exclut.

### Disponibilité du code et des données
L'archive de recherche contient les 50 observations de calibration et les deux scores de suivi, les prévisions horodatées et leurs résultats, quatre journaux de contrôle, les routines numériques, les scripts d'analyse, les sources des figures et le manuscrit. L'analyse initiale s'arrête à 18 h 15 et les journaux de suivi vont jusqu'à 19 h 30 le 25 décembre 2026. L'archive permet de reproduire les ajustements à partir des scores agrégés. Répéter les entraînements ou le rééchantillonnage des conversations exige les poids, les états d'entraînement et les conversations individuelles.
