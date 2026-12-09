# As2ila dyal l'ostada o l'ajwiba – b darija

Hada nefs l'fichier `QR_Soutenance.md`, walakin b darija bach tfhmo l'fikra mzyan.
F l'soutenance jawbo b l'français (l'jawab b l'français kayn f `QR_Soutenance.md`).

**É1** = Étudiant 1 (data) · **É2** = Étudiant 2 (model) · **É3** = Étudiant 3 (V3 o bilan) · ⭐ = so2al kayji bzaf

**Qa3ida:** jaweb f 2–3 jomal, o 3ti ra9m men l'présentation. Ila ma 3reftich: « Ma 9isnahch, o hadi khetwa jaya mzyana. »

---

## Partie 1 – Contexte (slides 1–5) · É1

**⭐ Q1. 3lach khtartou had l'sujet?**
> Fake news kayntachrou b sor3a o b ktra, o détection automatique t9der t3awen. Walakin l'so2al l'7a9i9i dyalna: wach model ja b ra9m 3ali f corpus wa7ed, ykhdem mzyan f blassa okhra? Hadi chart bach ytst3mel f l'7a9i9a.

**Q2. Chno l'farq bin détecter fake news o vérifier un fait?**
> Vérifier = t9aren l'khbar m3a preuves men barra. L'model dyalna ma kaychof ta source dyal l'7a9i9a, kaykhdem ghir b patterns dyal l'ktaba. Donc kaycla ssifi texte, ma kayt'akkedch men l'facts.

**⭐ Q3. Wach 3awdtou nefs l'article dyal Alghamdi?**
> La. Homa khdmo 3la tweets o commentaires, 7na adaptina l'architecture l articles kamlin b l'anglais. Khdina l'fikra (CNN, BiGRU, attention hiérarchique, style), walakin machi reproduction, donc ma n9droch n9arnou les ar9am dyalna m3a dyalhom.

**Q4. 3lach macro F1 o machi accuracy?**
> Les classes machi mtsawyin: WELFake ~55% REAL, GossipCop ~75% REAL. Macro F1 kat3ti nefs l'importance l REAL o FAKE. Accuracy t9der tkoun 3alya ghir 7it l'model kaygoul dima l'classe l'kbira.

---

## Partie 2 – Données et méthode (slides 6–9) · É1

**⭐ Q5. 3lach WELFake?**
> Corpus kbir o public (72 alf article), fih l'texte kaml, o hadchi mnasseb l model hiérarchique. PAN2020 kan 3la auteurs, o FakeNewsNet f l'bdya ma kanch fih l'texte b sahla. Mn b3d l9ina l'machakil dyal WELFake, o hadchi howa l'analyse dyalna.

**Q6. 3lach 7iydtou ISOT?**
> Kan kay3ti ar9am 3alyin f l'dakhel walakin transfert khayb. Nefs l'mochkil li dresna mn b3d f WELFake. Kanou essais exploratoires, machi b nefs l'protocole.

**⭐ Q7. Kifach mn3tou articles chbih b b3dhom ykounou f train o test?**
> B MinHash o LSH l9ina les quasi-doublons (Jaccard ≥ 0,80), o kol groupe 7ttinah f partition wa7da. L'méthode ta9ribiya: kat9ell l'risque bzaf walakin ma kat7iydouch 100%, o hadchi mktoub f l'slide.

**Q8. 3lach minimum 50 kelma?**
> L'model kaykhdem b les jomal. Texte 9sir ma fihch jomal kafyin bach l'hiérarchie o l'attention ykoun 3ndhom ma3na, o ghaliban kaykounou ghir bou9ayat wla ghalat f l'extraction.

**Q9. 3lach REAL = 0 o FAKE = 1, o fiche dyal WELFake katgoul l'3eks?**
> Hadi convention dyal l'CSV dyalna, o st3mlnaha nefs l'7aja f kolchi. Tableau dyal les marqueurs kay'akked: "Reuters" kayn f 15% dyal REAL o 2% dyal FAKE. L'mohim howa nefs l'convention f training, évaluation o l'app.

**⭐ Q10. 3lach l'model ma kaychofch l'titre o l'source?**
> Bach ma n3tiwhch l'jawab direct, 7it f WELFake l'source ghaliban kat7eddad l'label. Walakin l9ina bli athar dyal l'source ba9ya f l'texte ("via : breitbart", "Reuters"), o hadchi howa li kayfesser l'shortcut.

**Q11. 3lach vocab o scaler ghir 3la train?**
> Bach ma ykounch leakage. Ila st3melna val wla test, l'model ghayst3fed men ma3loumat 3la data dyal l'évaluation, o les ar9am ghaykounou mnfokhin.

**Q12. 3lach GloVe o machi BERT?**
> eHCAN l'asli kayst3mel embeddings statiques, o bghina nb9aw fidèles l l'fikra. GloVe gelé khfif f training. BERT o RoBERTa f les perspectives.

**Q13. 3lach 48 jomla × 50 kelma?**
> Compromis: kay'couvri ktar l'articles o ma kayklch bzaf dyal mémoire GPU. Li zayed kayt9ta3, o li na9es kayt3mmer b padding, o l'model kay'ignorih b masque.

**Q14. Chno kat9is les 13 features?**
> 6 dyal surface (toul, majuscules, ar9am, ponctuation…), 6 pourcentages dyal catégories grammaticales (noms, verbes, adjectifs…), o score sentiment VADER. Standardisés 3la train.

---

## Partie 3 – Modèle et résultats V2 (slides 10–13) · É2

**⭐ Q15. 3lach CNN o BiGRU b jouj?**
> Kaykmmlo b3dhom: CNN kay9bet motifs sghar (expression d 3 kelmat), BiGRU kay9bet contexte twil f jouj l'jihat. Mn b3d attention katkhtar a hamm kelmat o jomal.

**Q16. Chno l'farq bin GRU o LSTM?**
> Jouj kayt'fekkrou f sequence. GRU fih 2 portes blast 3: bssat o asra3, o ghaliban kayjib résultats 9rab. Howa li f l'architecture l'asliya.

**Q17. Attention l chno kat'sle7?**
> Kat3ti poids l kol kelma f l'jomla, o l kol jomla f l'article, o katdir moyenne pondérée. L'model kayrkkez 3la l'mohim, o 7na n9edro nchoufou chno st3mel.

**⭐ Q18. 3lach les features stylistiques ma zadou walou?**
> Texte bou7do jab 99%, ma b9at ta marge. O l'style deja kayban f l'texte. L'farq bin les configs (~0,1 point) b7al l'farq bin les seeds, donc ma 3ndou ta ma3na.

**⭐ Q19. Chno homa seeds 42, 43, 44? 3lach 3?**
> Seed kay'fixi l'hasard dyal training: initialisation, tartib dyal data, dropout. B 3 seeds kant'akdo bli l'résultat machi zher: texte seul 99,05 / 99,11 / 98,99, farq ghir 0,06. 42 ghir tradition.

**Q20. 3lach khtartou seed 43?**
> 7it jab a7ssen macro F1 f validation. Test t7el merra wa7da mn b3d had l'ikhtiyar, bach yb9a mesta9il.

**Q21. Les hyperparamètres, kifach khtartouhom?**
> AdamW m3a weight decay, dropout 0,4, gradient clipping, early stopping (patience 3, max 15 epochs). Ma derna ta recherche kbira: l'ra9m kan deja 3ali, o l'mochkil l7a9i9i ban f l'data.

**⭐ Q22. Wach l'model fih overfitting?**
> Machi overfitting l3adi: val loss 9rib men train loss, o test = validation. L'mochkil akhor: **biais dyal l'corpus**. L'model kaygénéralisi mzyan f WELFake, walakin machi barra menno.

**Q23. Kifach t9ra confusion matrix?**
> Les stours = l'7a9i9a, les colonnes = l'prédiction. 3430 REAL o 2526 FAKE s7a7; 24 REAL tgaddo FAKE o 38 FAKE tgaddo REAL. Ya3ni 62 ghalta men 6018.

**Q24. Wach chouftou les 62 ghalta?**
> Ma 7lelnahomch b tafsil. Ghaykoun mzyan nchoufou wach homa articles bla marqueurs dyal source. Hadi khetwa jaya f l'analyse d'erreurs.

**⭐ Q25. FA-KES 3la sujet akhor, normal l'model ykhser, la?**
> Chi chwiya ah, o 9elnaha: l'écart fih changement de domaine o shortcuts. Walakin AUC 0,49 = **hasard**: l'model ma b9a kayfre9 walou. Ila kan t3llem fake news b chakl 3am, kan ghayhbat chwiya machi ytaye7 kaml. O GossipCop tta howa ja 34%.

**Q26. Chno howa AUC?**
> Khod article FAKE o REAL b l'hasard: AUC = probabilité bli l'model kay3ti score kbar l FAKE. 1 = parfait, 0,5 = hasard. Ma kat3tamedch 3la seuil 0,5.

**Q27. 3lach l'model 9al FAKE l 345 men 409 article crédible?**
> Articles FA-KES ma fihomch style Reuters li l'model kayrbet b REAL. Bla had l'marqueur kaymil l FAKE. Hadchi mtta9 m3a hypothèse dyal shortcut, walakin ma byyennahch direct.

---

## Partie 4 – Shortcut learning (slides 14–18) · É2 o É3

**⭐ Q28. 3errf shortcut learning b kelmat bsita.**
> L'model kayt3llem indice sahel mrtabet m3a labels f l'corpus, blast l'mahamma l7a9i9iya. Mithal: y3ref l'site blast ma yfhem l'contenu. Kaykhdem f nefs l'corpus, o kayfchel mli l'indice kaytghiyyeb.

**⭐ Q29. Wach attention kat'prouvi bli l'model kayst3mel l'source?**
> La, attention machi preuve causale: katwerri chno st3mel l'model, machi 3lach 9errer. Hadi 3lach akkednaha b 9yas akhor: les marqueurs f l'corpus kaml (slide 16) o fchel f l'transfert.

**Q30. 6 men 12, échantillon sghir.**
> Ah, illustration qualitative machi statistique. L'preuve b ar9am kayna f slide jaya, 3la train kaml.

**⭐ Q31. Kifach jbtou 76,71% b ghir 10 marqueurs? (É3)**
> Kol article wella 10 variables 0/1 (wach fih "Reuters", "via:", contractions altérées…), o drrbna régression logistique. Bla ma t9ra l'contenu, kat'classi 77% s7a7 f validation. Donc format o source kaydirou ktar l'khedma.

**Q32. Chno hiya "contraction altérée"? (É3)**
> Contraction tme7at menha l'apostrophe: "don t" blast "don't". Artefact technique dyal chi sources: kayn f 45% dyal FAKE o 5% dyal REAL. Ma 3ndou ta 3ala9a b sda9 wla kdb.

**Q33. Chno kaybeyyen exemple dyal adverbes? (É3)**
> F WELFake, FAKE kayst3mlo adverbes ktar men REAL (+0,78). F FA-KES had l'farq ta9riban ghber (−0,08). Donc 9a3ida dyal style t3llmnaha f corpus ma kat'b9ach f akhor.

**⭐ Q34. Chno kaygoul article Calvo o Laureano? (É3)**
> Kaybeyyen bli ar9am 3alyin f WELFake wla ISOT jayin chi chwiya men tachabuh dyal l'corpus o l'source, o l'transfert bin corpus kayhbet bzaf. Ma 3awdnach expériences dyalhom, walakin résultats dyalna f nefs l'ittijah.

---

## Partie 5 – V3 (slides 19–23) · É3

**⭐ Q35. 3lach zedtou GossipCop o PolitiFact?**
> Labels dyalhom men sites dyal fact-checking, o fihom sujets okhrin (célébrités, siyasa). L'hadaf: l'model ma yb9ach y3tamed ghir 3la 3adat WELFake.

**Q36. Khlet corpus mekhtalfin ma kaykhle9ch shortcut jdid?**
> Ah, risque: l'model y9der yrbet sujet "célébrités" b label. Hadi 3lach kan9isou les résultats **3la 7sab kol domaine**, machi ghir global.

**Q37. PolitiFact fih ghir 221 article, wach ynfa3?**
> Sghir bzaf, o 49 article f test = incertitude kbira, o mktoub f les slides. Ghir domaine zayed, machi asas dyal ay conclusion.

**⭐ Q38. 3lach ma 9semtouch par média?**
> WELFake ma kay3tich l'source dyal kol article, khass n3awdo nbniwha. FakeNewsNet fih colonne domaine. Split par média hiya l'perspective l'oula, 7it hiya a7ssen tari9a bach njerrbo 3la sites jdad.

**Q39. w_d l chno kat'sle7?**
> Bla pondération, WELFake (60 alf) kaytghellb, o les domaines sghar ma kay7sbouch. L'formule katkebber weight dyal sghar, m3a plafond 3 bach ma nkebbrouch PolitiFact bzaf.

**⭐ Q40. 3lach baselines TF-IDF o machi eHCAN 3la V3?**
> Bghina nvalidiw V3 b models sri3in o wad7in 9bel ma nkhserou GPU 3la eHCAN. Training eHCAN 3la V3 hiya l'khetwa l'oula f perspectives.

**Q41. 3lach GossipCop tla3 men 34% l 71%?**
> LR1 3emmro ma chaf article 3la célébrités, donc transfert khayb. LR4 chafhom f training. Kay'akked bli l'model ma kaygénéralisich l domaine ma chafouch.

**⭐ Q42. Ila hakka, 3lach FA-KES ma tla3ch?**
> 7it FA-KES ba9i domaine jdid: sujet akhor, sources okhrin, annotation mekhtalfa. Tzid domaines ma3roufin katsle7 had les domaines, machi domaine jdid. Conclusion: diversité bou7dha ma tkfich.

---

## Partie 6 – Bilan (slides 24–26) · É3

**⭐ Q43. Ila kmmeltou, chno ghatdirou l'awal?**
> 3 dyal l'7wayej b tartib: split par média, n7iydo les marqueurs o nt'akdo bli TF-IDF hbat, o n3awdo training eHCAN 3la V3. Mn b3d n9arnou m3a RoBERTa.

**Q44. Wach BERT ghaysle7 l'mochkil?**
> Ghaliban la bou7do: model a9wa kayt3llem tta howa les shortcuts li f l'data. Khass nsle7o l'data o l'évaluation l'awal, o l'model mn b3d.

**⭐ Q45. Wach l'projet fachel?**
> La. L'résultat l'asasi machi 99%, howa annaha **byyenna, 9isna o fessarna** 3lach 99% ma kaygénéralisich. Conclusion mfida o mtta9a m3a l'recherche.

**Q46. Wach l'app t9der ttst3mel men l'nass?**
> La, machi ka outil de vérification. Kat3ti classe, score o attention, walakin score kay3ks style t3llemnah f WELFake, machi l'7a9i9a. Prototype dyal démonstration.

**Q47. Chno t3llemti nta?**
> Khass tchouf l'data 9bel ma tti9 f ra9m, dima 9aren b baseline bssit, o jerreb 3la corpus men barra. Ra9m 3ali bzaf khass yt'verifia, machi yt7tafel bih.

---

## As2ila pièges (jawab 9sir)

| So2al | Jawab |
|---|---|
| « 99%, ghzal bzaf, la? » | « Ah, hadchi bdbt li byyenna. » |
| « 3lach ma 7iydtouch WELFake? » | « L'machakil dyalo homa l'résultat dyalna; 9isnahom o 9arnahom m3a corpus khrin. » |
| « Wach verifiitou les labels? » | « Machi wa7ed b wa7ed; jayin men les sources. Ktebnaha ka limite. » |
| « Ch7al khda training? » | « GPU T4 f Kaggle, max 15 epochs l kol training, m3a early stopping. » |
| « Seuil 0,5 wach howa l'a7ssen? » | « Fixinah bla ma nbeddlouh, bach ma n'optimisiwch 3la test. AUC ma kat3tamedch 3lih. » |
| So2al ma 3reftich | « Ma 9isnahch; hadi khetwa jaya mzyana. » |
