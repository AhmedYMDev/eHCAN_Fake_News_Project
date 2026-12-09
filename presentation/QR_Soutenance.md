# Questions probables du jury et réponses – Soutenance eHCAN

Organisation : questions classées par slide. Pour chaque question : **qui répond** (É1 = données, É2 = modèle, É3 = V3 et bilan) et **la réponse à donner**.
Les questions marquées ⭐ sont les plus probables.

Règle d'or : répondre en **2 ou 3 phrases**, avec un chiffre de la présentation si possible. Si vous ne savez pas : « Nous ne l'avons pas mesuré ; ce serait une bonne prochaine étape. »

---

## Partie 1 – Contexte (slides 1 à 5) · É1

**⭐ Q1. Pourquoi ce sujet ? Quel est l'intérêt ?** (slide 3)
> Les fausses informations circulent vite et en grand volume ; une détection automatique pourrait aider à les repérer. Mais notre projet montre surtout une question de recherche : un modèle très performant sur un corpus est-il fiable ailleurs ? C'est la condition pour un usage réel.

**Q2. Quelle est la différence entre détecter une fausse information et vérifier un fait ?** (slide 3)
> Vérifier un fait, c'est comparer une affirmation à des preuves externes. Notre modèle ne fait que classer un texte à partir de régularités d'écriture. Il ne consulte aucune source de vérité. C'est pour cela que nous écrivons : « détecter des régularités textuelles ne signifie pas vérifier les faits ».

**⭐ Q3. Avez-vous reproduit l'article d'Alghamdi et al. ?** (slide 5)
> Non. L'article travaille sur des tweets et des commentaires ; nous avons adapté l'architecture à des articles complets en anglais. Nous gardons l'idée centrale (CNN, BiGRU, attention hiérarchique, style), mais ce n'est pas une reproduction exacte, donc nos chiffres ne sont pas comparables aux leurs.

**Q4. Pourquoi la macro F1 plutôt que l'accuracy ?** (slide 4)
> Les classes ne sont pas équilibrées : environ 55 % REAL et 45 % FAKE dans WELFake, et 75 % REAL dans GossipCop. La macro F1 donne le même poids aux deux classes, alors que l'accuracy peut être élevée en favorisant la classe majoritaire.

---

## Partie 2 – Données et méthode (slides 6 à 9) · É1

**⭐ Q5. Pourquoi avoir choisi WELFake ?** (slide 6)
> C'est un grand corpus public (72 000 articles) avec le corps des articles, ce qui convient à une architecture hiérarchique. PAN2020 concernait des auteurs, et FakeNewsNet ne donnait pas facilement le texte au début. Nous avons découvert ensuite ses limites, et c'est justement l'objet de notre analyse.

**Q6. Pourquoi ne pas avoir gardé ISOT ?** (slide 6)
> Il donnait de très bons scores internes mais un mauvais transfert lors de nos essais. C'est le même phénomène que nous étudions ensuite sur WELFake. Ces essais étaient exploratoires, sans protocole identique.

**⭐ Q7. Comment avez-vous évité que des articles presque identiques se retrouvent en train et en test ?** (slide 7)
> Avec MinHash et LSH, nous détectons les quasi-doublons (Jaccard ≥ 0,80), puis nous plaçons chaque groupe de doublons dans une seule partition. La méthode est approximative : elle réduit fortement le risque mais ne le supprime pas totalement, ce que nous indiquons sur la slide.

**Q8. Pourquoi un minimum de 50 mots ?** (slide 7)
> Le modèle travaille au niveau des phrases. Un texte trop court ne contient pas assez de phrases pour que la hiérarchie et l'attention aient un sens, et ce sont souvent des fragments ou des erreurs d'extraction.

**Q9. Pourquoi REAL = 0 et FAKE = 1, alors que la fiche WELFake dit l'inverse ?** (slide 8)
> C'est la convention de notre CSV local, et nous l'appliquons partout de façon cohérente. Le tableau des marqueurs le confirme : « Reuters » apparaît dans 15 % des articles REAL contre 2 % des FAKE. L'important est que la convention soit la même à l'entraînement, à l'évaluation et dans l'application.

**⭐ Q10. Pourquoi le modèle ne voit-il ni le titre ni la source ?** (slide 8)
> Pour éviter de lui donner directement la réponse : la source détermine souvent le label dans WELFake. Pourtant, nous avons découvert que des traces de la source restent dans le corps du texte (« via : breitbart », « Reuters »). C'est exactement ce qui explique le shortcut.

**Q11. Pourquoi le vocabulaire et le scaler uniquement sur le train ?** (slide 8)
> Pour éviter la fuite de données : si on utilisait la validation ou le test, le modèle bénéficierait indirectement d'informations sur les données d'évaluation, et les scores seraient trop optimistes.

**Q12. Pourquoi GloVe et pas BERT ?** (slide 9)
> L'architecture eHCAN de référence utilise des embeddings statiques, et nous voulions rester fidèles à son principe. GloVe gelé est aussi plus léger à entraîner. Les modèles pré-entraînés comme BERT ou RoBERTa font partie de nos perspectives.

**Q13. Pourquoi 48 phrases × 50 mots ?** (slide 9)
> C'est un compromis entre couvrir la majorité des articles et limiter la mémoire GPU. Les phrases et mots en trop sont coupés, ceux qui manquent sont remplis par du padding, que le modèle ignore grâce à un masque.

**Q14. Que mesurent les 13 caractéristiques ?** (slide 9)
> Six indices de surface (longueur, majuscules, chiffres, ponctuation…), six proportions de catégories grammaticales (noms, verbes, adjectifs…), et un score de sentiment VADER. Elles sont standardisées sur le train.

---

## Partie 3 – Modèle et résultats V2 (slides 10 à 13) · É2

**⭐ Q15. Pourquoi combiner CNN et BiGRU ?** (slide 10)
> Ils sont complémentaires : le CNN capte des motifs locaux de quelques mots, comme une expression, et le BiGRU capte le contexte plus long, dans les deux sens. L'attention choisit ensuite les mots et phrases les plus utiles.

**Q16. Quelle est la différence entre GRU et LSTM ?** (slide 10)
> Les deux mémorisent une séquence. Le GRU a deux portes au lieu de trois : il est plus simple et plus rapide, avec des performances souvent proches. C'est le choix de l'architecture de référence.

**Q17. À quoi sert l'attention ?** (slide 10)
> Elle donne un poids à chaque mot dans une phrase, puis à chaque phrase dans l'article, et fait une moyenne pondérée. Le modèle se concentre ainsi sur l'essentiel, et nous pouvons voir quelles parties il a utilisées.

**⭐ Q18. Pourquoi les caractéristiques stylistiques n'apportent-elles rien ?** (slide 11)
> Le texte seul atteint déjà 99 %, il reste très peu de marge. De plus, le style est en partie déjà capté par le texte lui-même. Les écarts entre configurations (≈ 0,1 point) sont du même ordre que les écarts entre graines : ils ne sont pas significatifs.

**⭐ Q19. Que sont les graines 42, 43, 44 ? Pourquoi trois ?** (slide 11)
> Une graine fixe le hasard de l'entraînement : initialisation des poids, ordre des données, dropout. Avec trois graines, nous vérifions que le résultat ne dépend pas de la chance. Pour le texte seul : 99,05 %, 99,11 % et 98,99 %, soit un écart de 0,06 point. 42 est une valeur conventionnelle.

**Q20. Pourquoi avoir choisi la graine 43 ?** (slide 11)
> Elle a obtenu la meilleure macro F1 sur la validation. Le test n'a été ouvert qu'une seule fois, après ce choix, pour qu'il reste une évaluation indépendante.

**Q21. Quels hyperparamètres et comment les avez-vous choisis ?** (slide 11)
> AdamW avec weight decay, dropout 0,4, gradient clipping, early stopping avec une patience de 3 et au maximum 15 époques. Nous n'avons pas fait de recherche d'hyperparamètres poussée : le score était déjà très élevé, et le vrai problème s'est révélé être les données.

**⭐ Q22. Votre modèle fait-il de l'overfitting ?** (slide 12)
> Pas au sens classique : la perte de validation reste proche de celle d'entraînement, et le score de test est égal à celui de validation. Le problème est différent : c'est un **biais du corpus**. Le modèle généralise très bien à WELFake, mais pas en dehors.

**Q23. Comment lire la matrice de confusion ?** (slide 12)
> Les lignes sont la vérité, les colonnes la prédiction. 3 430 REAL et 2 526 FAKE bien classés ; 24 REAL classés FAKE et 38 FAKE classés REAL. Soit 62 erreurs sur 6 018 articles.

**Q24. Avez-vous regardé les 62 erreurs ?** (slide 12)
> Nous ne les avons pas analysées en détail. Ce serait utile pour voir si ce sont des articles sans marqueurs de source. C'est une bonne prochaine étape d'analyse d'erreurs.

**⭐ Q25. FA-KES traite un autre sujet : n'est-il pas normal que le modèle échoue ?** (slide 13)
> En partie, oui, et nous le disons : l'écart mélange changement de domaine et raccourcis appris. Mais une AUC de 0,49, c'est le hasard : le modèle ne garde aucune capacité de discrimination. S'il avait appris une notion générale de fausse information, on attendrait une baisse, pas un effondrement. Et nous observons aussi un mauvais transfert vers GossipCop (34 %).

**Q26. Qu'est-ce que l'AUC ?** (slide 13)
> Si on prend un article FAKE et un article REAL au hasard, l'AUC est la probabilité que le modèle donne un score plus élevé au FAKE. 1 = parfait, 0,5 = hasard. Elle ne dépend pas du seuil 0,5.

**Q27. Pourquoi le modèle prédit-il FAKE pour 345 articles crédibles sur 409 ?** (slide 13)
> Les articles de FA-KES n'ont pas le style d'agence de type Reuters que le modèle associe à REAL. Sans ce marqueur, il penche vers FAKE. C'est cohérent avec l'hypothèse du raccourci, mais nous ne l'avons pas démontré directement.

---

## Partie 4 – Shortcut learning (slides 14 à 18) · É2 puis É3

**⭐ Q28. Pouvez-vous définir le shortcut learning simplement ?** (slide 14)
> Le modèle apprend un indice facile, corrélé aux labels dans le corpus, au lieu de la tâche visée. Par exemple, reconnaître le site d'origine au lieu de juger le contenu. Cela marche sur le même corpus, et échoue dès que l'indice disparaît.

**⭐ Q29. L'attention prouve-t-elle que le modèle utilise la source ?** (slide 15)
> Non, l'attention n'est pas une preuve causale : elle montre ce que le modèle utilise, pas pourquoi il décide. C'est pour cela que nous la confirmons par une autre mesure : les marqueurs dans tout le corpus (slide 16) et les mauvais transferts.

**Q30. 6 articles sur 12, c'est un petit échantillon.** (slide 15)
> Oui, c'est une illustration qualitative, pas une statistique. La preuve quantitative vient de la slide suivante, qui porte sur tout le train.

**⭐ Q31. Comment avez-vous obtenu 76,71 % avec seulement 10 marqueurs ?** (slide 16) · É3
> Nous avons représenté chaque article par 10 variables binaires (présence de « Reuters », de « via: », de contractions altérées, etc.) et entraîné une régression logistique. Sans lire le contenu, elle classe correctement 77 % des articles de validation. Cela montre que le format et la provenance suffisent déjà pour une grande partie du travail.

**Q32. Qu'est-ce qu'une « contraction altérée » ?** (slide 16) · É3
> Une contraction dont l'apostrophe a disparu, comme « don t » au lieu de « don't ». C'est un artefact technique de certaines sources : présent dans 45 % des FAKE contre 5 % des REAL. Il n'a aucun rapport avec la véracité.

**Q33. Que montre l'exemple des adverbes ?** (slide 17) · É3
> Dans WELFake, les FAKE utilisent nettement plus d'adverbes que les REAL (+0,78 en unités standardisées). Dans FA-KES, cet écart disparaît presque (−0,08). Une règle de style apprise sur un corpus ne tient donc plus sur un autre.

**⭐ Q34. Que dit l'article de Calvo et Laureano ?** (slide 18) · É3
> Ils montrent que les très bons scores sur des corpus comme WELFake ou ISOT viennent en partie de leur homogénéité et de leur provenance, et que les transferts entre corpus se dégradent fortement. Nous n'avons pas reproduit leurs expériences, mais nos résultats vont dans le même sens.

---

## Partie 5 – V3 (slides 19 à 23) · É3

**⭐ Q35. Pourquoi ajouter GossipCop et PolitiFact ?** (slide 19)
> Leurs labels viennent de sites de fact-checking, et ils apportent d'autres thèmes (célébrités, politique). L'idée est que le modèle ne puisse plus s'appuyer sur les seules habitudes de WELFake.

**Q36. Mélanger des corpus aussi différents ne crée-t-il pas un nouveau raccourci ?** (slide 19)
> Si, c'est un risque : le modèle peut associer le thème « célébrités » à un label. C'est pour cela que nous mesurons les résultats **par domaine** et pas seulement globalement.

**Q37. PolitiFact n'a que 221 articles. Est-ce utile ?** (slide 20)
> Il est très petit, et ses 49 articles de test donnent une forte incertitude. Nous l'indiquons sur les slides. Il sert surtout de domaine supplémentaire, pas de base de conclusion.

**⭐ Q38. Pourquoi vos partitions ne sont-elles pas séparées par média ?** (slide 20)
> WELFake ne fournit pas la source de chaque article : il faudrait la reconstruire. FakeNewsNet, lui, a une colonne de domaine. La séparation par média est notre première perspective, car c'est la meilleure façon de tester sur des sites jamais vus.

**Q39. À quoi sert la pondération w_d ?** (slide 21)
> Sans pondération, WELFake (60 000 articles) domine l'apprentissage, et les petits domaines comptent peu. La formule augmente le poids des petits domaines, avec un plafond de 3 pour éviter de trop amplifier PolitiFact.

**⭐ Q40. Pourquoi des baselines TF-IDF et pas eHCAN sur V3 ?** (slide 21)
> Nous voulions d'abord valider le corpus V3 avec des modèles rapides et transparents, avant d'engager le coût GPU d'eHCAN. Le réentraînement d'eHCAN sur V3 est la première étape de nos perspectives.

**Q41. Pourquoi GossipCop passe-t-il de 34 % à 71 % ?** (slide 22)
> Avec LR1, le modèle n'a jamais vu d'articles sur les célébrités : il transfère très mal. Avec LR4, il en voit à l'entraînement. Cela confirme qu'un modèle généralise mal vers un domaine qu'il n'a pas vu.

**⭐ Q42. Alors, pourquoi FA-KES ne s'améliore-t-il pas ?** (slide 23)
> Parce que FA-KES reste un domaine inédit : autre thème, autres sources, autre façon d'annoter. Ajouter des domaines connus améliore ces domaines, pas un domaine nouveau. C'est notre conclusion : la diversité seule ne suffit pas.

---

## Partie 6 – Bilan (slides 24 à 26) · É3

**⭐ Q43. Si vous deviez continuer, que feriez-vous en premier ?** (slide 24)
> Trois choses, dans l'ordre : séparer les données par média, retirer les marqueurs identifiés puis vérifier que TF-IDF baisse, et réentraîner eHCAN sur V3. Ensuite, comparer avec un modèle pré-entraîné comme RoBERTa.

**Q44. Un transformer comme BERT résoudrait-il le problème ?** (slide 24)
> Probablement pas seul : un modèle plus puissant apprend aussi les raccourcis présents dans les données. Il faut d'abord corriger les données et l'évaluation ; le modèle vient ensuite.

**⭐ Q45. Votre projet est-il un échec ?** (slide 26)
> Non. Notre résultat principal n'est pas le 99 %, c'est d'avoir montré, mesuré et expliqué pourquoi ce 99 % ne se généralise pas. C'est une conclusion utile et cohérente avec la littérature.

**Q46. Votre application peut-elle être utilisée par le public ?** (slide 25)
> Non, pas comme outil de vérification. Elle donne une classe, un score et l'attention, mais ce score reflète le style d'écriture appris sur WELFake, pas la vérité. C'est un prototype de démonstration.

**Q47. Qu'avez-vous appris personnellement ?** (général)
> Qu'il faut regarder les données avant de faire confiance à un score, toujours comparer à une baseline simple, et tester sur un corpus externe. Un score très élevé doit être vérifié, pas célébré.

---

## Questions pièges et réponses courtes

| Question | Réponse |
|---|---|
| « 99 %, c'est trop beau, non ? » | « Oui, c'est exactement ce que nous montrons. » |
| « Pourquoi ne pas avoir arrêté WELFake ? » | « Ses limites sont justement notre résultat ; nous les mesurons et les comparons à d'autres corpus. » |
| « Avez-vous vérifié les labels ? » | « Pas un par un ; ils sont hérités des sources. Nous l'indiquons comme une limite. » |
| « Combien de temps d'entraînement ? » | « Sur GPU T4 dans Kaggle, au maximum 15 époques par entraînement, avec early stopping. » |
| « Le seuil 0,5 est-il optimal ? » | « Nous l'avons fixé sans l'ajuster, pour ne pas optimiser sur le test. L'AUC, elle, ne dépend pas du seuil. » |
| Question inconnue | « Nous ne l'avons pas mesuré ; ce serait une bonne prochaine étape. » |
