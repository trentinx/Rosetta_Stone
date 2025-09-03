1) Dans un réseau de neurone a propagation avant, les neurones sont répartis en couche, et ne possède de connections que vert les couches suivantes. Modéliser de façons graphiques on obtient ceci :

![Alt text](./img/01-img-01.png)


 
	Source de l’image : https://moncoachdata.com/blog/comprendre-les-reseaux-de-neurones/
La couche d’entré reçois les valeurs d’entré du réseau, la couche de sorti sort les valeurs que l’on récupère, et les couches situées aux milieux sont nommé couche cachée. 

La valeur de sortie de chaque neurone est alors envoyée vers les connections, qui multiplie la valeur par leurs poids avant de l’envoyer a leur neurone d’arriver. Chaque neurone effectue ensuite la somme des valeurs reçus en entré, l’ajoute a sont biais, et passe la valeur dans ça fonction d’activation avant de l’envoyer a ses connections. L’apprentissage peut ensuite se faire de différentes façons, la méthode la plus utilisé étant la décente du gradient. Que l’on fait alors remonter le gradient d’une couche à l’autre afin d’adapter les poids et les biais à l’erreur. 

