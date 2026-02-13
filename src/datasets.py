from datasets import load_dataset
import pandas as pd


class IndoSum:
    def __init__(self, mode=None):
        """
        A class for handling the IndoSum dataset.
        Args:
            mode (str): The mode of the dataset. Options are None and "val_on_train".
                        If mode is set to "val_on_train", then ds["train"] is a copy of ds["validation"].
        """
        self.ds = load_dataset("joshuasiagian/indosum")
        if mode == "val_on_train":
            self.ds["train"] = self.ds["validation"]

    def ds(self):
        """
        Return the dataset.
        """
        return self.ds

    def to_pd(self, type="train"):
        """
        Convert the dataset to a pandas DataFrame.

        Args:
            type (str): The split to convert to a DataFrame. Options are "train", "validation", and "test".
        """
        return pd.DataFrame(self.ds[type])
    
    # update the self.ds value
    def update(self, new_ds):
        """
        Update the dataset.
        
        Args:
            new_ds (datasets.Dataset): The new dataset to update to.
            
        Returns:
            datasets.Dataset: The updated dataset.
        """
        self.ds = new_ds
        
        return self.ds

