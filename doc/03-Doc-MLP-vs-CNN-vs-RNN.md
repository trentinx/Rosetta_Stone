1.3 Comparaison des architectures :
            
            1.3.1 Cas d'usage MLP :
                Le MLP (multi layered perceptron) comme vue précédemment, et un modèle n'ayant aucun moment de faire remonter l'information au couche précédente. Par conséquent, il ne possède pas de mémoire. Il est donc plutôt inefficace lorsque mis en place de séquence de donnée de longueur inconnue. Car il ne se souvient pas des séquences précédemment traitées. Si les données sont très structurées en vecteur de taille fix, et peut avoir du mal à gérer des données spatiales car il prend en entré un vecteur et non des matrices. 

            1.3.2 Cas d'usage CNN :
                Le CNN (convolusional neural network) possède des couches de convolution, composé de matrice appliquant sur les données l'opération mathématique de la convolution. Cella équivaux donc a appliqué des filtres au données, afin d'en extraire les features avant d'arriver à des couches de neurone plus classique. L'avantage d'un CNN est ça capacité à gérer les données spatiales, car il peut par exemple extraire facilement les features d'une image, ce qui le rend très performant pour la classification d'image. Cependant, le CNN n'a là encore aucun moyen de se "rappeler" des inputs vus précédemment, et aura donc du mal à gérer les séries temporelles. Il a également besoin que les données aient les mêmes dimensions. 

            1.3.3 Cas d'usage RNN :
                Le RNN (Récursive Neural Network) fonctionne similairement à un MLP, sauf que des connections reparte vers les couches précédentes. L'ors de l'input suivant, les valeurs de ces connections sont ensuite injecté dans les neurones d'arrivé, et affectant le résultat suivant. L'avantage d'un tel système et le fait de possédé une "mémoire" car les précédents inputs affectent le résultat des inputs suivant. Cette mémoire permet au réseau de gérer les séries temporelles de manière beaucoup plus efficace qu'un MLP ou même un CNN. Puisque l'on peut considérer un texte comme série temporelle, les RNN sont égal très adapté au traitement de texte. De même, si l'on ne connait pas à l'avance la taille de l'input, on peut facilement le séparé en input plus petit, considéré comme une série temporelle. Cela rend ce type de réseau de neurone très versatile. Cependant, contrairement à un CNN ce type de réseau de neurone aura du mal à gérer les données spatiales. 




