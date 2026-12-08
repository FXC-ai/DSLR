import pandas as pd
import plotly.express as px

try :
    dataset = pd.read_csv('datas/dataset_train.csv')
except Exception as e:
    print("The file datas/dataset_train.csv is unavaible.")
    print(type(e).__name__, " ", str(e))
    exit()

features = [
            "Astronomy",
            "Defense Against the Dark Arts",
            "Hogwarts House",
            "Last Name",
            "First Name"
        ]

hogwarts_house = ["Hufflepuff", "Gryffindor", "Ravenclaw", "Slytherin"]

hogwarts_house_color = dict(Hufflepuff="#f1f422", Gryffindor="#c7462f", Ravenclaw="#3333af", Slytherin="#294103")

try:
    df = dataset[features]
    index_vals = df['Hogwarts House'].replace(hogwarts_house_color)
except Exception as e :
    print("The features of the dataset are not the as expected.")
    print(type(e).__name__, " ", str(e))
    exit()

try :
    fig = px.scatter(
            df,
            x="Astronomy",
            y="Defense Against the Dark Arts",
            color="Hogwarts House",
            hover_data=['First Name', 'Last Name'],
            title="Similar features"
        )
    fig.show()
except Exception as e :
    print("Impossible to create the histogram")
    print(type(e).__name__, " ", str(e))
    exit()


