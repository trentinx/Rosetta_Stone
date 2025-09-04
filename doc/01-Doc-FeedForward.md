1.1 Réseaux de Neurones Feedforward :

            1.1.1 Fonctionnement et propagation de l'information :
                Dans un réseau de neurone a propagation avant, les neurones sont répartis en couche, et ne possède de connections que vert les couches suivantes. L'information se déplace donc uniquement de la couche d'input, vers la couche d'output. 

            1.1.2 Architecture et composants :
                La couche d’entré reçois les valeurs d’entré du réseau, la couche de sorti sort les valeurs que l’on récupère, et les couches situées aux milieux sont nommé couche cachée. La valeur de sortie de chaque neurone est alors envoyée vers les connections, qui multiplie la valeur par leurs poids avant de l’envoyer à leur neurone d’arriver. Chaque neurone effectue ensuite la somme des valeurs reçus en entré, y ajoute son biais, et passe la valeur dans sa fonction d’activation avant de l’envoyer à ses connections. Modéliser de façons graphiques on obtient ceci :

![Alt text](./img/01-img-01.png)

Source de l’image : https://moncoachdata.com/blog/comprendre-les-reseaux-de-neurones/
            
            1.1.3 Avantages et limitations :
                L'avantage de ce réseau et qu'il permet de traité des données abstraite, cependant il ne possède pas de mémoire, il ne se souvient donc pas des inputs passés, ce qui le rend peut performant sur des séries temporelles. En plus de cella il faut que les inputs qui lui soit présenté possède toute la même taille : ils ne peuvent pas excéder la taille de la couche d'input. De plus, ce type de réseau a du mal à gérer les données spatiales, car ne prenant en entré que des vecteurs, une valeur ne peut donc avoir que 2 valeurs "voisine".

