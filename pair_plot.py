import pandas as pd
import plotly.graph_objects as go

try :
    dataset = pd.read_csv('datas/dataset_train.csv')
except Exception as e:
    print("The file datas/dataset_train.csv is unavaible.")
    print(type(e).__name__, " ", str(e))
    exit()

features = [
            "Hogwarts House",
            "Arithmancy",
            "Astronomy",
            "Herbology",
            "Defense Against the Dark Arts",
            "Divination","Muggle Studies",
            "Ancient Runes","History of Magic",
            "Transfiguration","Potions",
            "Care of Magical Creatures",
            "Charms",
            "Flying"
        ]


hogwarts_house = ["Hufflepuff", "Gryffindor", "Ravenclaw", "Slytherin"]

hogwarts_house_color = dict(
        Hufflepuff="#f1f422",
        Gryffindor="#c7462f",
        Ravenclaw="#3333af",
        Slytherin="#294103"
    )

try:
    df = dataset[features]
    index_vals = df['Hogwarts House'].replace(hogwarts_house_color)
except Exception as e :
    print("The features of the dataset are not the as expected.")
    print(type(e).__name__, " ", str(e))
    exit()

try:
    fig = go.Figure(
        data=go.Splom(
            dimensions = [
                dict(label='Arithmancy'[:12], values=df['Arithmancy']),
                dict(label='Astronomy'[:12], values=df['Astronomy']),
                dict(label='Herbology'[:12], values=df['Herbology']),
                dict(label='Defense Against the Dark Arts'[:12], values=df['Defense Against the Dark Arts']),
                dict(label='Divination'[:12], values=df['Divination']),
                dict(label='Muggle Studies'[:12], values=df['Muggle Studies']),
                dict(label='Ancient Runes'[:12], values=df['Ancient Runes']),
                dict(label='History of Magic'[:12], values=df['History of Magic']),
                dict(label='Transfiguration'[:12], values=df['Transfiguration']),
                dict(label='Potions'[:12], values=df['Potions']),
                dict(label='Care of Magical Creatures'[:12], values=df['Care of Magical Creatures']),
                dict(label='Charms'[:12], values=df['Charms']),
                dict(label='Flying'[:12], values=df['Flying'])
            ],
            diagonal_visible=False,
            showupperhalf=False,
            text=df['Hogwarts House'],
            marker=dict(
                color=index_vals,
                showscale=False,
                line_color='white',
                line_width=0.5
                )
            )
        )
    fig.update_layout(
        margin=dict(l=200),
        height=1400,
        title=dict(text='Pair of marks for each matter'),
    )
    fig.show()
except Exception as e :
    print("Impossible to create the histogram")
    print(type(e).__name__, " ", str(e))
    exit()