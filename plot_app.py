import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os


file_path = os.path.join("data", "data.csv")

if not os.path.exists(file_path):
    print("File not found ")
    exit()

df = pd.read_csv(file_path)


print("\n Data Info:")
print("Number of rows:", df.shape[0])
print("Number of columns:", df.shape[1])
print("\nColumns names:", df.columns.tolist())

print("\nColumns details:")
for i, col in enumerate(df.columns):
    print(f"{i+1}. {col}")


plot_type = input("\nEnter plot type (scatter / line / box): ").strip().lower()


x = input("Enter X column: ").strip()
y = None

if plot_type in ["scatter", "line"]:
    y = input("Enter Y column:").strip()


if x not in df.columns:
    print("Invalid X column")
    exit()

if y and y not in df.columns:
    print("Invalid Y column")
    exit()


plt.figure(figsize=(6, 4))

if plot_type == "scatter":
    sns.scatterplot(x=df[x], y=df[y])

elif plot_type == "line":
    sns.lineplot(x=df[x], y=df[y])

elif plot_type == "box":
    sns.boxplot(x=df[x])

else:
    print("Invalid plot type")
    exit()

plt.title("Data Visualization")


os.makedirs("output", exist_ok=True)
save_path = os.path.join("output", "plot.png")

plt.savefig(save_path, bbox_inches='tight')
plt.show()

print(f"\n Plot saved at: {save_path}")