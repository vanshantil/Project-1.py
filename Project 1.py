#Data cleaning and preprocessing Tool project in Python
import pandas as pd
import numpy as np

class DataCleaningTool:
    def __init__(self, file_path):
        self.data = pd.read_csv(file_path)
        print("✅ Data Loaded Successfully!")

    def handle_missing_values(self, method='mean'):
        print("\nHandling Missing Values...")
        for column in self.data.columns:
            if self.data[column].isnull().sum() > 0:
                if method == 'mean' and self.data[column].dtype != 'object':
                    self.data[column].fillna(self.data[column].mean(), inplace=True)
                elif method == 'median' and self.data[column].dtype != 'object':
                    self.data[column].fillna(self.data[column].median(), inplace=True)
                elif method == 'mode':
                    self.data[column].fillna(self.data[column].mode()[0], inplace=True)
                else:
                    self.data.dropna(subset=[column], inplace=True)
        print("✅ Missing Values Handled.")

    def remove_duplicates(self):
        before = self.data.shape[0]
        self.data.drop_duplicates(inplace=True)
        after = self.data.shape[0]
        print(f"\n✅ Removed {before - after} duplicate rows.")

    def handle_outliers(self):
        print("\nDetecting and Handling Outliers (Using IQR Method)...")
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            Q1 = self.data[col].quantile(0.25)
            Q3 = self.data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = ((self.data[col] < lower_bound) | (self.data[col] > upper_bound)).sum()
            self.data[col] = np.where(self.data[col] > upper_bound, upper_bound,
                               np.where(self.data[col] < lower_bound, lower_bound, self.data[col]))
            print(f"Column '{col}': {outliers} outliers adjusted.")
        print("✅ Outlier Treatment Completed.")


    def save_cleaned_data(self, output_path="cleaned_data.csv"):
        self.data.to_csv(output_path, index=False)
        print(f"\n✅ Cleaned data saved to '{output_path}'.")

if __name__ == "__main__":
    tool = DataCleaningTool("data.csv")  # replace with your dataset name
    tool.handle_missing_values(method='mean')
    tool.remove_duplicates()
    tool.handle_outliers()
    tool.save_cleaned_data()