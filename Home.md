# Collaborative Filtering

Czy możliwe jest stworzenie systemu rekomendacji w prosty sposób a jeżeli tak to jak to zrobić aby powstał system skalowalny, niezawodny i jednocześnie prosty w obsłudze?

Oczywiście można próbować implementować samemu algorytm CF ale istnieje prostszy sposób a mianowicie użycie systemu Apache Spark, który w jednej ze swoich bibliotek posiada gotową do użycie klasę [ALS](https://spark.apache.org/docs/latest/api/scala/index.html#org.apache.spark.ml.recommendation.ALS)(Alternating Least Squares matrix factorization). Wszystko co należy zrobić to przygotować dane, nauczyć model a następnie z jego pomocą wygenerować predykcję dla wybranego użytkownika.

Prezentowany w pliku CFRecommendationExample.scala ma za zadanie pokazać, że przy użyciu Sparka i bazy Redis. Spark używany jest do nauczenia modelu predykcji a wyniki przechowywane są w bazie Redis. Dzięki takiemu podejściu posiadamy dostęp do gotowych wyników i nie musimy ich generować za każdym razem gdy są potrzebne co jest zazwyczaj procesem zarówno czaso- jak i zasobochłonnym.  

Aby uruchomić przykład należy posiadać działające środowisko sbt i bazę Redis. Przykład uruchamiamy w następujący sposób:

`sbt "run --redis redis://<host>:<port>/<database> --userId 0"`

Wynik powinien wyglądać następująco:

```
Loading
Selection
Rank = 4
Root Mean Squared Error = 0.9250037976904782
Rank = 6
Root Mean Squared Error = 0.9281230076793064
Rank = 8
Root Mean Squared Error = 0.9325203676152268
Rank = 10
Root Mean Squared Error = 0.9240288693660431
Rank = 12
Root Mean Squared Error = 0.9267082330052683
The Best Rank = 10
The Best RMSE = 0.9240288693660431
Training userId: 0
Connecting to: 192.168.10.10:6379/1
Top 10 Predicted Movies:
        TopMovie(83318,"Goat,4.798008803527713)
        TopMovie(83411,Cops (1922),4.798008803527713)
        TopMovie(83359,"Play House,4.798008803527713)
        TopMovie(67504,Land of Silence and Darkness (Land des Schweigens und der Dunkelheit) (1971),4.798008803527713)
        TopMovie(121231,It Follows (2014),4.59437094946923)
        TopMovie(6918,"Unvanquished,4.468252741251533)
        TopMovie(92494,Dylan Moran: Monster (2004),4.4572616432578265)
        TopMovie(3216,"Vampyros Lesbos (Vampiras,4.4572616432578265)
        TopMovie(26587,"Decalogue,4.374557368024412)
        TopMovie(6063,May (2002),4.373243014814633)
Prediction
Connecting to: 192.168.10.10:6379/1
Top 10 Predicted Movies(Reclamation):
        TopMovie(83411,Cops (1922),4.798008803527713)
        TopMovie(83359,"Play House,4.798008803527713)
        TopMovie(83318,"Goat,4.798008803527713)
        TopMovie(67504,Land of Silence and Darkness (Land des Schweigens und der Dunkelheit) (1971),4.798008803527713)
        TopMovie(121231,It Follows (2014),4.59437094946923)
        TopMovie(6918,"Unvanquished,4.468252741251533)
        TopMovie(92494,Dylan Moran: Monster (2004),4.4572616432578265)
        TopMovie(3216,"Vampyros Lesbos (Vampiras,4.4572616432578265)
        TopMovie(26587,"Decalogue,4.374557368024412)
        TopMovie(6063,May (2002),4.373243014814633)
[success] Total time: 30 s, completed Aug 11, 2017 4:07:01 PM
```

Więc w jaki sposób nauczyć ALS model? W pierwszej kolejności należy przygotować dane. W tym przykładzie korzystamy z danych MovieLens. Plik ratings.csv zawiera dane pod postacią:
user, item, rate, timestamp
Po załadowaniu danych

```val ratingData = sc.textFile(ratingDataFile)```

w metodzie selectBestRank dzielimy dane na treningowe i testowe

```val Array(training, test) = ratings.randomSplit(Array(trainingSplit, 1-trainingSplit))```

zgodnie z zasadą, że model uczymy na jednym zestawie danych (dane treningowe) a następnie walidujemy je na zupełnie innym (dane testowe)

Na przygotowanych danych treningowych uczymy model używając metody ALS.train

```val ratingsModel = ALS.train(training, rank, numIterations, 0.1)```

dla różnych wartości parametru rank a następnie bazując na wyliczonym współczynniku RMSE wybieramy najlepszy model. I to wszystko!!

Czy to już koniec? No nie całkiem. Mając tak nauczony model oczywiście możemy przewidywać preferencje użytkowników ale jedynie tych którymi dysponujemy. Jeżeli chcemy uzyskać rekomendacje dla wybranego użytkownika wywołujemy metodę:

```newRatingsModel.recommendProducts(userId, 10)```

gdzie pierwszy parametr to numer użytkownika a drugi to liczba preferowanych produktów (w naszym przypadku filmów).

Aby w docelowym systemie nie wykorzystywać za każdym razem silnika Spark wynik zapisujemy w bazie Redis a dostęp do danych odbywa się już poza Sparkiem dzięki czemu jest on szybki.

A co z nowymi użytkownikami? Dla nowo przybyłych należy w bezpośredni lub pośredni sposób zebrać ich preferencje a następnie dodać do posiadanej bazy danych uczących 

```val newRatings = ratings.union(newUserRatingDF)```

i nauczyć model jeszcze raz a dane zapisać w bazie. Ten proces musi odbywać się za każdym razem gdy nowy użytkownik pojawia się w systemie lub wtedy gdy zmieniają się jego preferencje. 

A co gdy nie znamy preferencji użytkownika? Wtedy możemy posłużyć się inną metodą a mianowicie metodą Content Based Recommendation którą zaprezentuję w [tym](https://github.com/jacekrozwadowski/ContentBasedRecommender) przykładzie.