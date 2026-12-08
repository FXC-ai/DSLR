import plotly.graph_objects as go
from plotly.subplots import make_subplots

import pandas as pd

pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.width', 1000)

try :
    dataset = pd.read_csv('datas/dataset_train.csv')
except Exception as e:
    print("The file datas/dataset_train.csv is unavaible.")
    print(type(e).__name__, " ", str(e))
    exit()

matters = [
    "Arithmancy",
    "Astronomy",
    "Herbology",
    "Defense Against the Dark Arts",
    "Divination",
    "Muggle Studies",
    "Ancient Runes",
    "History of Magic",
    "Transfiguration",
    "Potions",
    "Care of Magical Creatures",
    "Charms",
    "Flying"]

hogwarts_house = ["Hufflepuff", "Gryffindor","Slytherin","Ravenclaw"]
hogwarts_house_colors = dict(Hufflepuff="#f1f422", Gryffindor="#c7462f", Ravenclaw="#3333af", Slytherin="#294103")

try :
    dataset_matter = dataset[["Hogwarts House", "Arithmancy","Astronomy","Herbology","Defense Against the Dark Arts","Divination","Muggle Studies","Ancient Runes","History of Magic","Transfiguration","Potions","Care of Magical Creatures","Charms","Flying"]]
except Exception as e :
    print("The features of the dataset are not the as expected.")
    print(type(e).__name__, " ", str(e))
    exit()

try:
    fig = make_subplots(rows=4, cols=4, subplot_titles=matters)
    for idx, matter in enumerate(matters):
        row = (idx // 4) + 1
        col_pos = (idx % 4) + 1
        for house in hogwarts_house:
            subset = dataset_matter[dataset_matter["Hogwarts House"] == house]
            fig.add_trace(
                go.Histogram
                (
                    x=subset[matter],
                    name=house,
                    showlegend=(idx == 0),
                    marker_color=hogwarts_house_colors.get(house),
                    opacity=0.75,
                    nbinsx=30
                ),
                row=row, 
                col=col_pos
            )
    fig.update_layout(
        barmode="overlay",
        height=1400,
        width=1200,
        title_text="Distribution of marks for each matter in Hogwarts"
    )
    fig.show()
except Exception as e :
    print("Impossible to create the histogram")
    print(type(e).__name__, " ", str(e))
    exit()