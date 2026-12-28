
import pandas as pd

print("========== PANDAS TEST ==========")

data = {
    "Plant": ["Tomato", "Potato", "Pepper"],
    "Disease": ["Early Blight", "Late Blight", "Healthy"]
}

df = pd.DataFrame(data)

print(df)

print("\nPandas working successfully!")
