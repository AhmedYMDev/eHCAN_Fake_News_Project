# Script oral – Étudiant 2 (slides 10 à 15)

Durée visée : 6 à 7 minutes, environ 1 minute par slide.
Pour chaque slide : **le texte à dire**, **l'exemple à donner**, **les mots-clés à prononcer clairement**, et **la transition**.

---

## Slide 10 – Architecture eHCAN entraînée (~1 min 15)

**À dire :**
> « Je vais maintenant vous présenter le modèle. eHCAN lit un article comme nous le ferions : d'abord les **mots**, pour comprendre chaque **phrase**, puis les phrases, pour comprendre l'**article**. C'est pour cela qu'on parle d'architecture **hiérarchique**.
>
> Au niveau des mots, chaque mot est transformé en un vecteur de 100 nombres grâce à **GloVe**. Un **CNN** repère ensuite des petits groupes de trois mots, comme des expressions. Un **BiGRU** lit la phrase dans les **deux sens**, pour tenir compte du contexte. Enfin, l'**attention** donne un poids à chaque mot pour garder les plus importants.
>
> On répète le même principe au niveau des phrases, et on obtient un score entre 0 et 1 : la probabilité que l'article soit FAKE.
>
> Une branche **stylistique** peut être ajoutée, mais le modèle retenu utilise le **texte seul**. »

**Exemple à donner :**
> « Prenons la phrase *"the senator did not approve the bill"*. Le CNN repère le groupe *"did not approve"*. Le BiGRU comprend que *"not"* change le sens de *"approve"*. Et l'attention donne plus de poids à ces mots qu'à *"the"*. »

**Mots-clés :** hiérarchique · mots → phrases → article · CNN · BiGRU · attention · texte seul

**Transition :**
> « Voyons maintenant comment nous avons entraîné et comparé ce modèle. »

---

## Slide 11 – Protocole expérimental et ablation (~1 min 15)

**À dire :**
> « Nous avons testé **trois configurations** : le texte seul, le texte avec 12 caractéristiques de style, et le texte avec 13 caractéristiques, en ajoutant le sentiment VADER.
>
> Chaque configuration a été entraînée avec **trois graines** : 42, 43 et 44. Une graine fixe le hasard de l'entraînement. En répétant trois fois, on vérifie que le résultat est **stable** et pas dû à la chance. Cela fait **neuf entraînements**.
>
> Le meilleur modèle est choisi **uniquement sur la validation**, jamais sur le test.
>
> Résultat : eHCAN atteint **99 %** de macro F1, et les caractéristiques de style n'apportent **aucun gain**. Mais regardez la première ligne : une simple **TF-IDF avec régression logistique** obtient déjà **94,6 %**. Un modèle aussi simple ne devrait pas faire aussi bien sur une tâche aussi difficile. C'était notre **premier signal d'alerte**. »

**Exemple à donner (graines) :**
> « Pour le texte seul, les trois graines donnent 99,05 %, 99,11 % et 98,99 %. L'écart n'est que de 0,06 point : le résultat est stable. »

**Mots-clés :** 3 configurations · 3 graines · 9 entraînements · validation · ablation · aucun gain · TF-IDF 94,6 % · signal d'alerte

**Transition :**
> « Nous avons ensuite évalué le modèle retenu sur le test. »

---

## Slide 12 – Un excellent résultat… en apparence (~1 min)

**À dire :**
> « Sur le test, que le modèle n'avait jamais vu, nous obtenons **98,95 %** de macro F1, avec seulement **62 erreurs sur 6 018 articles**.
>
> Dans la matrice de confusion, les lignes sont la vérité et les colonnes la prédiction : 24 articles REAL ont été classés FAKE, et 38 articles FAKE ont été classés REAL.
>
> Mais attention : ce test est séparé de l'entraînement, il vient pourtant du **même corpus**. Mêmes sites, même style, mêmes habitudes d'écriture. C'est pour cela que nous disons **"en apparence"**. »

**Exemple à donner :**
> « C'est comme réviser avec les annales d'un professeur et passer l'examen du même professeur : on réussit, mais cela ne prouve pas qu'on réussirait avec un autre professeur. »

**Mots-clés :** 98,95 % · 62 erreurs · matrice de confusion · même corpus · en apparence

**Transition :**
> « Nous avons donc fait passer au modèle l'examen d'un autre professeur. »

---

## Slide 13 – Le même modèle échoue sur FA-KES (~1 min)

**À dire :**
> « Nous avons testé **exactement le même modèle**, sans aucune modification, sur **FA-KES** : 769 articles sur le conflit syrien.
>
> La macro F1 passe de **99 % à 43 %**. L'accuracy est de 49 %, et l'**AUC de 0,49** : c'est le niveau du **hasard**, comme lancer une pièce. Le modèle classe même 345 articles crédibles sur 409 comme FAKE.
>
> Deux raisons se combinent : FA-KES traite un **autre thème** et définit ses labels autrement, et les indices appris sur WELFake n'y sont plus présents.
>
> Conclusion : le modèle a appris **WELFake**, pas la notion générale de fausse information. »

**Exemple à donner (AUC) :**
> « L'AUC répond à une question simple : si je prends un article FAKE et un article REAL au hasard, le modèle donne-t-il un score plus élevé au FAKE ? À 1, toujours. À 0,5, une fois sur deux, donc au hasard. »

**Mots-clés :** même modèle · 99 % → 43 % · AUC 0,49 · hasard · autre thème · a appris WELFake, pas les fake news

**Transition :**
> « Comment expliquer un tel écart ? Par un phénomène connu : le shortcut learning. »

---

## Slide 14 – Le shortcut learning (~1 min)

**À dire :**
> « Le **shortcut learning**, c'est quand un modèle apprend un **raccourci** : un indice facile qui est **corrélé** aux labels dans le corpus, mais qui ne **prouve** pas que l'article est vrai ou faux.
>
> Par exemple, la source, le style d'écriture, le thème ou le format. Sur le même corpus, cet indice suffit pour un très bon score. Sur un autre corpus, il disparaît, et le modèle échoue. »

**Exemple à donner :**
> « Imaginez un élève dont toutes les bonnes réponses, à l'entraînement, sont écrites en bleu. Il apprend à choisir la réponse bleue et obtient 100 %. Le jour où toutes les réponses sont en noir, il ne sait plus rien. Le modèle fait pareil : dans WELFake, les articles REAL viennent souvent de Reuters, et certains articles FAKE contiennent des formules typiques de leur site. »

**Mots-clés :** raccourci · corrélé ≠ preuve · source, style, format · disparaît sur un autre corpus

**Transition :**
> « Et ce raccourci, nous pouvons l'observer directement dans le modèle, grâce à l'attention. »

---

## Slide 15 – Ce que regarde le modèle : l'attention (~1 min 15) ⭐

**À dire :**
> « Pour chaque article FAKE de notre échantillon, nous avons regardé la phrase à laquelle le modèle donne le **plus de poids**.
>
> Voici ce que nous trouvons : *"watch the segment below"*, *"via : breitbart news"*, *"read more at wnd"*, *"submit your review"*.
>
> Ces phrases ne contiennent **aucune information** sur la véracité de l'article. Ce sont des **formules éditoriales** propres à certains sites. Pour **6 articles FAKE sur 12**, la phrase la plus importante pour le modèle est une formule de ce type.
>
> Le modèle n'a donc pas décidé que l'article était faux parce qu'il en a compris le contenu, mais parce qu'il a **reconnu le site**.
>
> Une précision : l'attention montre ce que le modèle **utilise**, ce n'est pas une preuve **causale**, et notre échantillon est petit. »

**Exemple à donner :**
> « *"via : breitbart news"* est une simple signature de site. Le modèle la voit, et il répond FAKE avec une probabilité de 1, sans avoir besoin de lire le reste. »

**Mots-clés :** plus de poids · formules éditoriales · aucune information · 6 sur 12 · reconnu le site · pas une preuve causale

**Transition vers l'Étudiant 3 :**
> « Ces indices ne sont pas des cas isolés. Mon collègue va maintenant montrer qu'ils sont mesurables dans tout le corpus, et comment nous avons essayé de corriger le problème. »

---

## Conseils pour l'oral

- **Montrer les chiffres du doigt** quand vous les citez (99 %, 43 %, 0,49, 6/12).
- **Faire une courte pause** après *"en apparence"* (slide 12) et après *"reconnu le site"* (slide 15) : ce sont les deux phrases que le jury doit retenir.
- **Ne pas lire les slides** : les chiffres sont écrits, vous expliquez ce qu'ils veulent dire.
- **Parler lentement** sur l'AUC et le shortcut learning : ce sont les notions les moins connues.

## Les 4 phrases à retenir absolument

1. « eHCAN lit les mots pour comprendre les phrases, et les phrases pour comprendre l'article. »
2. « Une simple TF-IDF obtient déjà 94,6 % : c'était notre premier signal d'alerte. »
3. « Le modèle a appris WELFake, pas la notion générale de fausse information. »
4. « Le modèle n'a pas compris le contenu : il a reconnu le site. »
