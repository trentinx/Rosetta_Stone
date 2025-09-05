1.1 Réseaux de Neurones Feedforward :

            1.1.1 Fonctionnement et propagation de l'information :
                Dans un réseau de neurone a propagation avant, les neurones sont répartis en couche, et ne possède de connections que vert les couches suivantes. L'information se déplace donc uniquement de la couche d'input, vers la couche d'output. 

            1.1.2 Architecture et composants :
                La couche d’entré reçois les valeurs d’entré du réseau, la couche de sorti sort les valeurs que l’on récupère, et les couches situées aux milieux sont nommé couche cachée. La valeur de sortie de chaque neurone est alors envoyée vers les connections, qui multiplie la valeur par leurs poids avant de l’envoyer à leur neurone d’arriver. Chaque neurone effectue ensuite la somme des valeurs reçus en entré, y ajoute son biais, et passe la valeur dans sa fonction d’activation avant de l’envoyer à ses connections. Modéliser de façons graphiques on obtient ceci :

![Alt text](./img/01-img-01.png)

Source de l’image : https://moncoachdata.com/blog/comprendre-les-reseaux-de-neurones/
            
            1.1.3 Avantages et limitations :
                L'avantage de ce réseau et qu'il permet de traité des données abstraite, cependant il ne possède pas de mémoire, il ne se souvient donc pas des inputs passés, ce qui le rend peut performant sur des séries temporelles. En plus de cella il faut que les inputs qui lui soit présenté possède toute la même taille : ils ne peuvent pas excéder la taille de la couche d'input. De plus, ce type de réseau a du mal à gérer les données spatiales, car ne prenant en entré que des vecteurs, une valeur ne peut donc avoir que 2 valeurs "voisine".

1.3 Comparaison des architectures :
            
            1.3.1 Cas d'usage MLP :
                Le MLP (multi layered perceptron) comme vue précédemment, et un modèle n'ayant aucun moment de faire remonter l'information au couche précédente. Par conséquent, il ne possède pas de mémoire. Il est donc plutôt inefficace lorsque mis en place de séquence de donnée de longueur inconnue. Car il ne se souvient pas des séquences précédemment traitées. Si les données sont très structurées en vecteur de taille fix, et peut avoir du mal à gérer des données spatiales car il prend en entré un vecteur et non des matrices. 

            1.3.2 Cas d'usage CNN :
                Le CNN (convolusional neural network) possède des couches de convolution, composé de matrice appliquant sur les données l'opération mathématique de la convolution. Cella équivaux donc a appliqué des filtres au données, afin d'en extraire les features avant d'arriver à des couches de neurone plus classique. L'avantage d'un CNN est ça capacité à gérer les données spatiales, car il peut par exemple extraire facilement les features d'une image, ce qui le rend très performant pour la classification d'image. Cependant, le CNN n'a là encore aucun moyen de se "rappeler" des inputs vus précédemment, et aura donc du mal à gérer les séries temporelles. Il a également besoin que les données aient les mêmes dimensions. 

            1.3.3 Cas d'usage RNN :
                Le RNN (Récursive Neural Network) fonctionne similairement à un MLP, sauf que des connections reparte vers les couches précédentes. L'ors de l'input suivant, les valeurs de ces connections sont ensuite injecté dans les neurones d'arrivé, et affectant le résultat suivant. L'avantage d'un tel système et le fait de possédé une "mémoire" car les précédents inputs affectent le résultat des inputs suivant. Cette mémoire permet au réseau de gérer les séries temporelles de manière beaucoup plus efficace qu'un MLP ou même un CNN. Puisque l'on peut considérer un texte comme série temporelle, les RNN sont égal très adapté au traitement de texte. De même, si l'on ne connait pas à l'avance la taille de l'input, on peut facilement le séparé en input plus petit, considéré comme une série temporelle. Cela rend ce type de réseau de neurone très versatile. Cependant, contrairement à un CNN ce type de réseau de neurone aura du mal à gérer les données spatiales. 




