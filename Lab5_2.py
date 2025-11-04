## SCRIPT ENTREGA 1 LAB 5

if __name__ == '__main__':
    ## Necesitamos comprobar que versión de python se está utilizando porque gensim no funciona en python 3.14, tenemos descargado también la versión 3.11
    import sys
    print("Versión de Python en uso:", sys.version)
    print("Ruta del intérprete:", sys.executable)

    import pandas as pd
    ## Cargamos los datos del dataset
    file_path = r"C:\Users\albap\OneDrive\Escritorio\Bootcamp IA\SPRINT 2\Lab 5\tmdb_5000_movies.csv"
    df_dataset = pd.read_csv(file_path,encoding = 'latin-1')

    # Importante ver cómo es el dataset para poder trabajar con él
    print(df_dataset.head())

    ## Limpieza de datos
    # Eliminamos columnas innecesarias (solo queremos el titulo y la sinopsis)
    df_dataset = df_dataset[['title', 'overview']] # Son las dos primeras columnas

    print("\n datset después de quitar las columnas no necesarias \n",df_dataset)
    # Verificamos cuántas filas tienen sinopsis vacía o nula
    print("Filas con sinopsis nula antes de limpiar:", df_dataset['overview'].isnull().sum())

    # Eliminamos las filas con overview vacío o nulo
    df_dataset = df_dataset.dropna(subset=['overview'])

    # Verificamos después de limpiar
    print("Filas con sinopsis nula después de limpiar:", df_dataset['overview'].isnull().sum())

    ## Preprocesamient de texto
    import re
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer
    # Descargar recursos necesarios de NLTK
    nltk.download('stopwords') # palabras irrelevantes, conjunciones y articulos
    nltk.download('wordnet')
    nltk.download('omw-1.4')

    # Definimos el lematizador y las stopwords
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))

    # Función de limpieza --> preprocesamiento
    def preprocess_text(text):
        # Minúsculas
        text = text.lower()
        # Eliminamos caracteres especiales y números
        text = re.sub(r'[^a-z\s]', '', text)
        # Tokenización --> Consiste en dividir el texto en palabras individuales.
        tokens = text.split()
        # Eliminamos stopwords y aplicamos lematización --> reduce las palabras a su raíz
        tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
        return ' '.join(tokens)

    # Aplicamos la función a la columna de mensajes
    df_dataset['clean_overview'] = df_dataset['overview'].apply(preprocess_text)

    print(df_dataset.head()) # Visualizamos el cambio de los mensajes 

    import gensim.downloader as api # Para representar las películas en un espacio numérico (word embeddings)

    # Cargamos un modelo de embeddings preentrenado (más ligero que GoogleNews)
    model = api.load("glove-wiki-gigaword-100")  # 100 dimensiones

    ## Obtener los embeddings de cada sinopsis, se convierte cada sinopssis en un vector promediando los embeddings de las palabras que contiene
    import numpy as np

    def get_sentence_vector(tokens, model):
        # Guardamos los vectores válidos (palabras que existen en el vocabulario del modelo) si hay palabras que no existen en el vocabulario las omitimos
        valid_words = [model[word] for word in tokens if word in model.key_to_index]
        if not valid_words:
            return np.zeros(model.vector_size)
        # Promedio de todos los embeddings de las palabras de la sinopsis
        return np.mean(valid_words, axis=0)

    # Calculamos el vector de cada sinopsis
    df_dataset['vector'] = df_dataset['clean_overview'].apply(lambda x: get_sentence_vector(x, model))

    ## Cálculo de similitud del coseno
    from sklearn.metrics.pairwise import cosine_similarity

    # Matriz de vectores (n_películas x dimensión del embedding)
    X = np.vstack(df_dataset['vector'].values)

    # Calculamos la matriz de similitud coseno
    similarity_matrix = cosine_similarity(X, X)

    ## Función para recomendar películas similares
    def recommend_movies(title, df_dataset, similarity_matrix, top_n=10):
        # Buscamos el índice de la película
        if title not in df_dataset['title'].values:
            print("Película no encontrada en el dataset.")
            return []

        idx = df_dataset.index[df_dataset['title'] == title][0]

        # Obtenemos las similitudes con todas las demás películas
        sim_scores = list(enumerate(similarity_matrix[idx]))

        # Ordenamos por similitud descendente (ignoramos la película original)
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:top_n+1]

        # Mostramos los títulos recomendados
        recommended_titles = [(df_dataset.iloc[i[0]]['title'],i[1]) for i in sim_scores]
        print(f"\n Películas similares a '{title}':")

        return recommended_titles

    # Pedir al usuario el título de una película
    movie_title = input("Introduce el título de una película: ")

    # Obtener recomendaciones
    recs = recommend_movies(movie_title, df_dataset, similarity_matrix, top_n=10)

    # Mostrar resultados
    if len(recs) > 0:
        print(f"\nPelículas similares a '{movie_title}':")
        recs_df = pd.DataFrame(recs, columns=['Película', 'Similitud'])
        print(recs_df.to_string(index=False))
    else:
        print("No se encontraron recomendaciones")
