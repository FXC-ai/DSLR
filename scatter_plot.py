import pandas as pd
import plotly.express as px

dataset = pd.read_csv('datas/dataset_train.csv')

features = [
            "Astronomy",
            "Defense Against the Dark Arts",
            "Hogwarts House",
            "Last Name",
            "First Name"
        ]

df = dataset[features]

hogwarts_house = ["Hufflepuff", "Gryffindor", "Ravenclaw", "Slytherin"]

hogwarts_house_color = dict(Hufflepuff="#f1f422", Gryffindor="#c7462f", Ravenclaw="#3333af", Slytherin="#294103")

index_vals = df['Hogwarts House'].replace(hogwarts_house_color)

fig = px.scatter(
        df,
        x="Astronomy",
        y="Defense Against the Dark Arts",
        color="Hogwarts House",
        hover_data=['First Name', 'Last Name'],
        title="Similar features"
    )
fig.show()


