# 0.

# 1. Réseaux de neurones à propagation avant

## 1.1. Définition

Un réseau neuronal feedforward (FFNN) est le type le plus basique de réseau neuronal artificiel. Il est appelé « feedforward » (à propagation directe) car les informations circulent dans une seule direction, de l'entrée vers la sortie, sans boucles ni cycles. C'est un peu comme une chaîne de montage à travers laquelle les données entrent par une extrémité et sont traitées à travers plusieurs couches jusqu'à ce qu'un résultat final apparaisse.


## 1.2. Fonctionnement


a. **Couche d'entrée:**
    C'est la couche par laquelle le réseau reçoit les données à traiter. Chaque nœud de cette couche représente une caractéristique ou un attribut des données d'entrée. Par exemple, pour une tâche de classification d'images de chats et de chiens, chaque nœud peut représenter l'intensité des pixels d'un emplacement spécifique de l'image.

b. **Couches cachées (une ou plusieurs):**
    Ces couches se trouvent entre les couches d'entrée et de sortie. Elles effectuent des transformations complexes sur les données d'entrée afin d'extraire des modèles et des caractéristiques qui aident à faire des prédictions. Un réseau peut avoir zéro, une ou plusieurs couches cachées.
    Chaque nœud d'une couche cachée reçoit des entrées de tous les nœuds de la couche précédente. Il effectue un calcul, puis transmet sa sortie à tous les nœuds de la couche suivante.

c. **Fonction d'activation :**
    Chaque nœud applique une fonction d'activation à la somme pondérée de ses entrées. Les fonctions d'activation introduisent une non-linéarité, qui est cruciale pour permettre au réseau d'apprendre des relations complexes. Les fonctions d'activation courantes comprennent :
*   **ReLU (unité linéaire rectifiée) :**  simple et largement utilisée ; elle produit la sortie si l'entrée est positive, sinon elle produit zéro.
        *   **Sigmoïde :** produit une valeur comprise entre 0 et 1, souvent utilisée dans les couches de sortie pour la classification binaire.
*   **Tanh (tangente hyperbolique) :** similaire à la sigmoïde, mais produit des valeurs comprises entre -1 et 1.

d. **Couche de sortie :**
    Cette couche produit la prédiction ou le résultat final du réseau. Le nombre de nœuds dans cette couche dépend de la tâche :
* **Classification binaire :** un nœud (produisant une probabilité comprise entre 0 et 1).
* **Classification multi-classes :**  un nœud par classe, chaque sortie représentant la probabilité d'appartenance à cette classe.
* **Régression :** un ou plusieurs nœuds, selon le nombre de valeurs que vous prédisez.

e. **Somme pondérée et biais :**
    * Avant d'appliquer une fonction d'activation, chaque nœud calcule une somme pondérée de ses entrées et ajoute un terme de biais :
        * `somme_pondérée = (entrée1 * poids1) + (entrée2 * poids2) + ... + biais`
        * Les poids représentent la force de la connexion entre les nœuds.  Le biais permet au réseau d'apprendre même lorsque toutes les entrées sont nulles.


**Entraînement d'un FFNN (rétropropagation):**

a. **Passage en avant :** les données d'entrée sont transmises au réseau, qui produit une prédiction.

b. **Calcul de l'erreur :** la différence entre la sortie prédite et la valeur cible réelle (la vérité terrain) est calculée à l'aide d'une fonction de perte (par exemple, l'erreur quadratique moyenne pour la régression, l'entropie croisée pour la classification).

c. **Rétropropagation :**  le signal d'erreur est propagé *en arrière* à travers le réseau, couche par couche. Pendant la rétropropagation, les gradients de la fonction de perte par rapport à chaque poids et biais sont calculés.

d. **Mise à jour des poids et des biais :** un algorithme d'optimisation (par exemple, la descente de gradient) utilise ces gradients pour ajuster les poids et les biais afin de réduire l'erreur. Le taux d'apprentissage contrôle l'ampleur de l'ajustement des poids à chaque étape.

e. **Répétition :** les étapes 1 à 4 sont répétées plusieurs fois, en utilisant différents lots de données d'apprentissage jusqu'à ce que le réseau converge (c'est-à-dire que l'erreur atteigne un niveau acceptable).


## 1.3. Déplacement de l'information à travers le réseau

Deux modes de déplacement:

*   **Flux unidirectionnel :** La principale caractéristique d'un réseau feedforward est que l'information circule dans une seule direction : de l'entrée vers la sortie. Il n'y a pas de cycles ou de boucles où l'information peut circuler en sens inverse au sein des couches pendant le passage en avant.
  
*   **Rétropropagation (pendant l'entraînement) :**  Alors que les données ne circulent que vers l'avant pendant la prédiction, *pendant l'entraînement*, il existe un mouvement « vers l'arrière » efficace des signaux d'erreur dans le cadre de l'algorithme de rétropropagation. Cela permet au réseau d'ajuster ses poids et ses biais en fonction de ses performances. Cependant, il ne s'agit pas d'un flux d'informations au sens littéral, mais d'un processus mathématique permettant de mettre à jour les paramètres.



# 2. Réseaux de neurones artificiels récurrents

## 2.1. Définition

Contrairement aux réseaux feedforward qui traitent les données dans un seul sens, les RNN sont conçus pour traiter des données *séquentielles*, c'est-à-dire des données pour lesquelles l'ordre est important. Par exemple, les données chronologiques (cours de la bourse), le langage naturel (phrases) ou les signaux audio.  Le terme « récurrent » fait référence à la capacité du réseau à mémoriser les informations passées et à les utiliser pour influencer le traitement futur.

## 2.2. Fonctionnement et déplacement de l'information à travers le réseau

a. **Entrée séquentielle :** un RNN reçoit les données d'entrée un élément à la fois, dans l'ordre. Par exemple, si on lui donne une phrase, il traite chaque mot séquentiellement.

b. **État caché :** C'est la principale différence par rapport aux FFNN.  À chaque étape, le RNN conserve un « état caché » (également appelé vecteur de contexte). L'état caché résume les informations sur les éléments passés de la séquence qui ont été traités jusqu'à présent.

c. **Traitement à chaque étape temporelle :** À chaque étape temporelle *t* :
*   Le RNN reçoit une entrée `x_t` et l'état caché précédent `h_(t-1)`.
*   Il combine ces entrées pour calculer un nouvel état caché `h_t`. Ce calcul implique généralement :
*   Une somme pondérée de l'entrée actuelle et de l'état caché précédent.
      *   Une fonction d'activation (comme ReLU, sigmoid ou tanh).
   *   Le RNN peut également produire une sortie `y_t` à chaque étape temporelle, en fonction de la tâche.  Par exemple, dans la modélisation du langage, on peut prédire le mot suivant dans une séquence.

d. **Récurrence :** le nouvel état caché `h_t` est ensuite renvoyé au réseau en tant qu'entrée pour l'étape temporelle *suivante*. Cette « récurrence » permet au réseau de conserver en mémoire les informations passées.

e. **Sortie finale :** après avoir traité toute la séquence, le RNN peut produire une sortie finale basée sur les informations accumulées dans son état caché.


## 2.3. Différence avec un réseau de neurones à propagation avant


| Caractéristique | Réseau de Neurones à Propagation Avant (FFNN) | Réseau de Neurones Récurrent (RNN) |
|---|---|---|
| **Type de Données** | Points de données indépendants | Données séquentielles (séries temporelles, texte, audio) |
| **Mémoire** | Pas de mémoire des entrées précédentes | Maintient un état caché pour se souvenir des informations passées |
| **Flux d'Information** | Unidirectionnel (entrée -> sortie) | Récurrent : l'information circule au fil du temps |
| **Architecture** | Couches de nœuds connectés en propagation avant | Nœuds avec connexions récurrentes, maintenant un état caché |
| **Cas d'Utilisation** | Classification de données tabulaires, tâches de régression où l'ordre n'est pas important | Modélisation du langage, traduction automatique, reconnaissance vocale, analyse vidéo |
| **Problème de Disparition des Gradients** | Moins sujet | Plus sujet (surtout les RNN simples) - atténué par les LSTM et GRU |

![Illustration](rnn_vs_ffnn.jpg)


* Les FFNN sont adaptés aux données statiques où l'ordre des entrées n'a pas d'importance.
* Les RNN excellent dans le traitement des données séquentielles, en mémorisant les informations passées pour faire des prédictions sur les éléments futurs d'une séquence.


# 3. Cas d’utilisations adaptés pour:

## 3.1. un MLP

*   **Cas d'utilisation des FFNN :**  classification de données tabulaires où l'ordre des caractéristiques n'a pas d'importance.
*   **Exemple :** prédiction du taux de désabonnement des clients à partir d'informations démographiques, de l'historique des achats et de l'activité sur le site web. Chaque caractéristique est indépendante ; le réseau apprend les relations entre elles afin de prédire si un client va partir.
    *   **Pourquoi le FFNN fonctionne bien :** les MLP sont excellents pour apprendre des relations non linéaires complexes dans des données tabulaires où les caractéristiques sont relativement indépendantes.
*   **Cas d'utilisation du RNN (moins courant, mais possible) :** prédire les valeurs futures sur la base d'observations passées *si* vous pouvez restructurer l'entrée pour la traiter comme une séquence. Cela est moins naturel pour un MLP.
    *   **Exemple :**  prédire les cours boursiers sur une courte période. Vous pouvez entrer une série de cours de clôture historiques (par exemple, les 5 derniers jours) et demander au RNN de prédire le cours du lendemain. Cependant, cela serait plus efficace avec une architecture RNN dédiée telle qu'un LSTM.
    *   **Pourquoi le RNN pourrait fonctionner :** pour capturer des tendances ou des modèles à court terme qui ne sont pas immédiatement évidents à partir de caractéristiques individuelles.

## 3.2. un CNN

**2. Réseau neuronal convolutif (CNN)**

*   **Cas d'utilisation du FFNN (rare) :**  après l'extraction des caractéristiques à l'aide des CNN, vous pouvez utiliser un FFNN comme couche de classification finale.
    *   **Exemple :** classification d'images : un CNN extrait les caractéristiques pertinentes des images (contours, textures, formes). La sortie des couches convolutives est aplatie et introduite dans un MLP afin de classer l'image dans différentes catégories (par exemple, chat, chien, oiseau).
*   **Pourquoi le FFNN fonctionne bien ici :**  le CNN a déjà effectué le travail fastidieux d'extraction des caractéristiques ; le FFNN apprend simplement à mapper ces caractéristiques à une décision de classification finale.
* **Cas d'utilisation du RNN (peu courant) :** analyse de séquences vidéo où les relations temporelles sont cruciales *après* l'extraction initiale des caractéristiques avec les CNN.
* **Exemple :** reconnaissance d'activités vidéo : un CNN extrait les caractéristiques spatiales de chaque image d'une vidéo. Un RNN traite ensuite la séquence de ces caractéristiques extraites pour reconnaître des actions telles que « marcher », « courir » ou « sauter ».
    *   **Pourquoi le RNN pourrait fonctionner :** pour capturer les dépendances temporelles entre les images qui sont importantes pour la reconnaissance des activités.
      
## 3.3. un RNN

**3. Réseau neuronal récurrent (RNN)**

*   **Cas d'utilisation du FFNN (non applicable) :**  Les RNN sont spécialement conçus pour traiter des données séquentielles et ne peuvent pas être utilisés efficacement comme un FFNN standard.
*   **Cas d'utilisation du RNN :** C'est là que les RNN excellent vraiment !
    *   **Exemple 1 : modélisation linguistique :** prédire le mot suivant dans une phrase à partir des mots précédents. Le RNN traite la séquence de mots un par un, mettant à jour son état caché pour capturer le contexte et prédire le mot suivant le plus probable.
    *   **Exemple 2 : traduction automatique :** traduction d'un texte d'une langue vers une autre. Un RNN encodeur lit la phrase d'entrée (par exemple en anglais) et crée un vecteur de contexte représentant le sens de la phrase. Un RNN décodeur utilise ensuite ce vecteur de contexte pour générer la phrase traduite (par exemple en français).
    - **Exemple 3 : prédiction de séries chronologiques :** prédiction des valeurs futures dans une série chronologique, telles que les cours boursiers ou les conditions météorologiques. Le RNN apprend à partir d'observations passées pour prévoir les tendances futures.
 

**Tableau des Utilisations par Architecture**

| Architecture | Cas d'Utilisation FFNN | Cas d'Utilisation RNN |
|---|---|---|
| MLP (Perceptron Multi-Couches) | Classification de données tabulaires (caractéristiques indépendantes) | Prédiction de tendances à court terme (restructuration des entrées en séquence) |
| CNN (Réseau Neuronal Convolutif) | Couche de classification finale après extraction de caractéristiques | Reconnaissance d'activité vidéo (dépendances temporelles après extraction de caractéristiques spatiales) |
| RNN (Réseau Neuronal Récurrent) | Non Applicable | Modélisation du langage, traduction automatique, prédiction de séries temporelles |



**Considérations clés :**

*   **Structure des données :** Le facteur le plus important dans le choix entre les FFNN et les RNN est la structure de vos données. Si l'ordre est important, utilisez un RNN (ou LSTM/GRU). Si les caractéristiques sont indépendantes, un FFNN est souvent un bon choix.
*   **Complexité :** les RNN sont généralement plus complexes à entraîner que les FFNN en raison de leurs connexions récurrentes et du risque de disparition des gradients.  Les LSTM et les GRU permettent d'atténuer ce problème.


# 4. Différents types de RNN:  explication et exemples sous forme d’illustration.

## 4.1. RNN de base (réseau Elman)

C'est le RNN fondamental. Il traite les données séquentielles étape par étape, en conservant un « état caché » qui représente les informations des étapes précédentes. À chaque étape, il prend une entrée et l'état caché précédent comme entrée pour produire une sortie et mettre à jour l'état caché.


![Illustration](rnn_elman.png)


Exemple : prédire le caractère suivant dans une séquence. Pour prédire la lettre suivante dans le mot « hello », le RNN traiterait « h », puis « e », puis « l », et utiliserait ces informations pour prédire à nouveau « l », et enfin « o ».
Limites : souffre de problèmes de gradient disparaissant/explosif.

## 4.2. LSTM (Long Short-Term Memory)

Conçus pour résoudre le problème du gradient disparaissant des RNN de base, les LSTM ont une structure cellulaire plus complexe avec des «portes» qui contrôlent le flux d'informations, ce qui leur permet d'apprendre les dépendances à long terme dans les séquences.


![Illustration](lstm.png)

Exemple : analyse des sentiments d'un long document. Un LSTM peut mémoriser le contexte important dès le début du document afin de déterminer avec précision son sentiment général, même si les phrases clés sont éloignées les unes des autres.
Caractéristiques principales : porte d'oubli, porte d'entrée, porte de sortie, état de cellule.



## 4.3. GRU (Gated Recurrent Unit)

C'est une version simplifiée du LSTM qui résout également le problème des gradients qui s'estompent. Elle combine les portes « forget » et « input » en une seule « porte de mise à jour ». Généralement plus rapide à entraîner que les LSTM, tout en offrant souvent des performances comparables.

![Illustration](gru.png)


Exemple : Traduction automatique : les GRU peuvent apprendre efficacement les relations entre les mots dans différentes langues, ce qui permet une traduction précise de phrases complexes.
Caractéristiques principales : Update Gate, Reset Gate, Hidden State.


## 4.4. RNNs Bidirectionels (Bi-RNNs)

Ils traitent la séquence d'entrée à la fois vers l'avant et vers l'arrière. Cela permet au réseau de prendre en compte le contexte futur lorsqu'il effectue des prédictions sur un intervalle de temps donné; utile lorsque la séquence entière est nécessaire pour obtenir une prédiction précise.

![Illustration](bi_rnn.png)

Exemple : reconnaissance d'entités nommées. L'identification des personnes, des organisations et des lieux dans une phrase nécessite souvent de prendre en compte le contexte avant et après l'entité. Un Bi-RNN peut analyser l'ensemble de la phrase pour effectuer une identification précise.
Caractéristique principale : deux RNN (avant et arrière) fonctionnant ensemble.


## 4.4. RNN empilés (Stacked RNNs)

Il s'agit de plusieurs couches RNN empilées les unes sur les autres. La sortie d'une couche devient l'entrée de la suivante, ce qui permet au réseau d'apprendre des représentations plus complexes des données.

![Illustration](stacked_rnn.avif)

Exemple : reconnaissance vocale : les couches inférieures peuvent extraire des caractéristiques de base telles que les phonèmes, tandis que les couches supérieures les combinent pour former des mots et des phrases.


# 5. Définitions des notions suivante: Exploding Gradients et Vanishing Gradients, puis propositions de solutions.
## 5.1. Exploding Gradients

a. Définition
Lors de la rétropropagation, les gradients deviennent excessivement importants, ce qui entraîne un apprentissage instable et peut potentiellement provoquer la divergence des poids du réseau (qui deviennent très importants).

b. Causes
Si les poids impliqués dans les calculs sont supérieurs à 1, des multiplications répétées peuvent conduire à une valeur tendant vers l'infini. Cela se produit souvent en raison de boucles de rétroaction au sein de la structure RNN.

c.Conséquences
le modèle devient très instable ; l'entraînement diverge et le réseau produit des résultats absurdes. Vous pouvez voir apparaître des valeurs NaN pendant l'entraînement.


## 5.2. Vanishing Gradients

a. Définition
Lors de l'entraînement d'un RNN, les gradients utilisés pour mettre à jour les poids du réseau deviennent progressivement plus petits à mesure qu'ils sont rétropropagés dans le temps. Cela signifie que les couches antérieures du réseau reçoivent très peu de signaux pour l'apprentissage, ce qui empêche efficacement leur capacité à s'améliorer. Le réseau a du mal à apprendre les dépendances à long terme, car les signaux d'erreur n'atteignent pas ces couches antérieures.

b. Causes
Dans les RNN, les gradients doivent remonter à travers de nombreuses étapes temporelles. Si les poids impliqués dans ces calculs sont inférieurs à 1 (ce qui est souvent le cas), des multiplications répétées peuvent conduire très rapidement à une valeur proche de zéro. Cela pose particulièrement problème lorsqu'il s'agit de longues séquences.

c. Conséquences
Le réseau « oublie » effectivement les informations des parties antérieures de la séquence, ce qui limite sa capacité à capturer les dépendances à long terme. Il peut fonctionner correctement sur des séquences courtes, mais moins bien sur des séquences plus longues.

## 5.3. Propositions de solutions


Solution | Description | Avantages | Inconvénients | Atténue la Disparition? | Atténue l'Explosion?
------- | -------- | -------- | -------- | -------- | --------
LSTMs/GRUs | Architecture de cellule spécialisée avec portes | Très efficace pour les dépendances à long terme | Plus complexe à implémenter | Oui | Oui
Gradient Clipping | Limite la magnitude des gradients | Facile à implémenter, stabilisation rapide | Ne traite pas la cause profonde | Oui (si le clipping empêche la disparition) | Oui
Initialisation des Poids | Initialisation appropriée des poids | Améliore la stabilité | Peut ne pas être suffisant seul | Indirectement | Indirectement
Adam/RMSprop | Algorithmes d'optimisation adaptatifs | Convergence plus rapide, meilleure gestion des gradients | Peut être plus complexe à ajuster | Oui | Oui
Régularisation | Empêche le surapprentissage | Contribue à la stabilité | N'est pas une solution directe | Indirectement | Indirectement


Pour la plupart des applications impliquant de longues séquences, les LSTM ou les GRU sont le choix privilégié. Ils offrent la meilleure combinaison d'efficacité et de robustesse.
Le clipping de gradient est souvent utilisé comme technique complémentaire, en particulier lors de l'entraînement de RNN très profonds.
Une initialisation correcte des poids et l'utilisation d'optimiseurs adaptatifs tels que AAdam peuvent encore améliorer les performances.



# 6. Limites et désavantages d'un RNN.
## 6.1. En matière de calcul:

*   **Traitement séquentiel :** il s'agit du principal goulot d'étranglement. Les RNN traitent intrinsèquement les données de manière séquentielle, étape par étape.  Cela signifie qu'ils ne peuvent pas paralléliser les calculs entre différentes parties de la séquence comme le font d'autres architectures (par exemple, les CNN). Cela ralentit considérablement l'entraînement et l'inférence, en particulier pour les séquences très longues.
*   **Gradients disparaissants/explosifs :** bien qu'il existe des solutions (LSTM, GRU, écrêtage des gradients), ces problèmes posent toujours des défis, en particulier avec les RNN extrêmement profonds ou ceux qui traitent des dépendances à très longue portée.  L'entraînement peut devenir instable et lent.
* **Difficulté de parallélisation :** en raison de leur nature séquentielle, il est difficile de paralléliser l'entraînement. Si des techniques telles que le mini-batching aident quelque peu, elles ne résolvent pas entièrement le problème fondamental de la dépendance séquentielle.
* **Coût de calcul des LSTM/GRU :** bien que ces architectures résolvent de nombreux problèmes de gradient, leurs structures cellulaires complexes introduisent davantage de paramètres et de calculs par rapport aux unités RNN plus simples. Cela augmente le coût de calcul par étape temporelle.

## 6.2. En rapport avec l'utilisation de la mémoire:

*   **Empreinte mémoire :** les RNN, en particulier ceux qui utilisent des LSTM ou des GRU, ont une empreinte mémoire importante en raison des nombreux paramètres contenus dans chaque cellule.  L'entraînement de grands modèles RNN sur du matériel limité (par exemple, des GPU avec une mémoire RAM insuffisante) peut poser problème.
*   **Rétropropagation dans le temps (BPTT) :** La BPTT est l'algorithme utilisé pour entraîner les RNN. Elle nécessite de stocker les activations de *toutes* les étapes temporelles précédentes pendant la rétropropagation. Cette exigence en matière de mémoire augmente de manière linéaire avec la longueur de la séquence.  Pour les séquences très longues, cela peut entraîner des erreurs de « mémoire insuffisante ».
* **BPTT tronqué :** pour atténuer le problème de mémoire du BPTT, une technique appelée BPTT tronqué est souvent utilisée. Elle limite le nombre d'étapes temporelles prises en compte pendant la rétropropagation. Si elle réduit l'utilisation de la mémoire, elle peut également conduire à un apprentissage sous-optimal si des dépendances importantes sont omises en raison de la troncature.
* **Gestion de l'état :** les RNN maintiennent un état interne qui représente les informations des étapes temporelles précédentes. La gestion efficace de cet état (en particulier dans les systèmes distribués) peut s'avérer complexe.


## 6.3. Autres limites et désavantages:

*   **Difficulté à capturer les dépendances à très longue portée :** bien que les LSTM et les GRU soient plus performants que les RNN simples, ils présentent encore des limites lorsqu'il s'agit de capturer des dépendances à très longue portée (par exemple, les relations entre des événements séparés par des centaines d'étapes temporelles).  Les mécanismes d'attention (utilisés dans les Transformers) les surpassent souvent dans ces scénarios.
*   **Interprétabilité :** comme de nombreux modèles d'apprentissage profond, les RNN peuvent être difficiles à interpréter. Il est difficile de comprendre *pourquoi* un RNN fait une prédiction particulière.
*   **Biais en faveur des informations récentes :** les RNN standard ont tendance à accorder plus d'importance aux informations récentes qu'aux informations antérieures en raison de la façon dont les gradients évoluent dans le temps.  Ce biais peut affecter les performances dans les tâches où le contexte à long terme est crucial.
 

# 7. Extensions d’un RNN créées afin de remédier à ses faiblesses

## 7.1. Architecture détaillée des LSTM 

*   **Entrée (xt) :** le vecteur d'entrée à l'instant *t*.
*   **État caché (ht-1) :**  l'état caché de l'instant précédent.
*   **État de la cellule (Ct) :** il s'agit de la mémoire centrale du LSTM, qui transporte les informations d'un instant à l'autre.

Au sein de la cellule LSTM, les calculs suivants sont effectués :

a.  **Porte d'oubli (ft) :**
*   Calculée à l'aide d'une fonction sigmoïde : `ft = σ(Wf * [ht-1, xt] + bf)`
*   `σ` : fonction d'activation sigmoïde (produit des valeurs comprises entre 0 et 1).
        *   `Wf` : matrice de poids pour la porte d'oubli.
*   `[ht-1, xt]` : concaténation de l'état caché précédent et de l'entrée actuelle.
*   `bf` : vecteur de biais pour la porte d'oubli.
*   La sortie `ft` détermine la quantité d'état de cellule *précédent* (Ct-1) à conserver.

b.  **Porte d'entrée (it) :**
* Calculée à l'aide d'une fonction sigmoïde : `it = σ(Wi * [ht-1, xt] + bi)`
* `Wi` : matrice de poids pour la porte d'entrée.
* `bi` : vecteur de biais pour la porte d'entrée.
    * La sortie `it` détermine la quantité de la *nouvelle* entrée à laisser entrer dans l'état de la cellule.

c.  **Mise à jour de l'état de la cellule (Ct) :**
*   `Ct = ft * Ct-1 + it * tanh(Wc * [ht-1, xt] + bc)`
*   `tanh` : fonction d'activation tangente hyperbolique (produit des valeurs comprises entre -1 et 1).
        *   `Wc` : matrice de poids pour la mise à jour de l'état de la cellule.
*   `bc` : vecteur de biais pour la mise à jour de l'état de la cellule.
    *   Cette équation combine l'oubli d'une partie de l'ancien état de la cellule (`ft * Ct-1`) avec l'ajout de nouvelles informations basées sur la porte d'entrée (`it * tanh(...)`).

d.  **Porte de sortie (ot) :**
* Calculée à l'aide d'une fonction sigmoïde : `ot = σ(Wo * [ht-1, xt] + bo)`
* `Wo` : matrice de poids pour la porte de sortie.
* `bo` : vecteur de biais pour la porte de sortie.
    *   La sortie `ot` détermine la quantité d'état de cellule à exposer en tant qu'état caché (ht) pour cette étape temporelle.

e.  **État caché (ht) :**
*   `ht = ot * tanh(Ct)`
*   Il s'agit de la sortie finale de la cellule LSTM à l'étape temporelle *t*.

## 7.2. Architecture détaillée des GRU

Les GRU simplifient l'architecture LSTM en fusionnant les portes « forget » et « input » en une seule porte « update ».

*   **Input (xt) :** le vecteur d'entrée à l'instant *t*.
*   **Hidden State (ht-1) :** l'état caché de l'instant précédent.
*   **État de la cellule (ht) :** Les GRU n'ont qu'un seul état de cellule, qui est également l'état caché.

Calculs :

a.  **Porte de mise à jour (zt) :**
*   `zt = σ(Wz * [ht-1, xt] + bz)`
*   `Wz` : Matrice de poids pour la porte de mise à jour.
        *   `bz` : vecteur de biais pour la porte de mise à jour.
    *   Détermine la quantité d'état caché précédent à conserver et la quantité de nouvelles informations à ajouter.

b.  **Porte de réinitialisation (rt) :**
    *   `rt = σ(Wr * [ht-1, xt] + br)`
        *   `Wr` : matrice de poids pour la porte de réinitialisation.
        *   `br` : vecteur de biais pour la porte de réinitialisation.
    *   Détermine la quantité d'état caché précédent à oublier lors de l'incorporation d'une nouvelle entrée.

c.  **État caché candidat (h̃t) :**
    *   `h̃t = tanh(Wh * [rt * ht-1, xt] + bh)`
        *   `Wh` : matrice de poids pour l'état caché candidat.
*   `bh` : vecteur de biais pour l'état caché candidat.

d.  **État caché (ht) :**
*   `ht = (1 - zt) * ht-1 + zt * h̃t`
*   Cette équation combine l'état caché précédent avec le nouvel état caché candidat, contrôlé par la porte de mise à jour.

## 7.3. Comparaison LSTM vs GRU

*   Les LSTM sont plus expressifs grâce à leur porte supplémentaire, ce qui leur permet potentiellement de modéliser des modèles plus complexes. Cependant, cela se fait au prix d'une complexité et d'un coût de calcul accrus.
*   Les GRU offrent un bon équilibre entre performances et efficacité. Ils obtiennent souvent des résultats comparables à ceux des LSTM tout en étant plus rapides à entraîner. Le choix entre LSTM et GRU dépend souvent de la tâche spécifique et des ressources disponibles.

Le tableau suivant synthétise les points de comparaison:

Absolutely! Here's the table comparing LSTM and GRU architectures, reproduced in French:

| Caractéristique | LSTM | GRU |
|---|---|---|
| **Nombre de portes (gates)** | 3 (Oubli, Entrée, Sortie) | 2 (Mise à jour, Réinitialisation) |
| **Paramètres** | Plus nombreux | Moins nombreux |
| **Coût computationnel** | Plus élevé | Moins élevé |
| **Gestion des dépendances à long terme** | Généralement considéré comme légèrement meilleur dans les scénarios très complexes | Très bon ; souvent comparable à LSTM |
| **Vitesse d'entraînement** | Plus lente | Plus rapide |
| **Complexité** | Plus complexe | Plus simple |