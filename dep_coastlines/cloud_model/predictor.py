from dea_tools.classification import predict_xr
from xarray import concat

from dep_coastlines.cloud_model import SavedModel


class ModelPredictor:
    def __init__(self, model: SavedModel):
        self.model = model
        self.codes = self.model.codes.groupby(self.model.response_column).first()

    def code_for_name(self, name):
        return (
            self.model.codes.reset_index()
            .set_index("code")
            .loc[name, self.model.response_column]
        )

    def calculate_mask(self, input):
        masks = []
        for year in input.year:
            prediction = predict_xr(
                self.model.model,
                input.sel(year=year)[self.model.predictor_columns],
                clean=True,
                proba=False,
            )
            prediction.coords["year"] = year
            masks.append(prediction)
        return concat(masks, dim="year")

    def apply_mask(self, input):
        datasets = input if isinstance(input, list) else [input]
        output = self._remove_clouds(datasets[0])
        for ds in datasets[1:]:
            # Only predict on years that can be used
            ds = ds.sel(year=ds.year[ds.year.isin(output.year)])
            # Some years may have no multi-year mosaic. Fill them with NaN
            # so they line up with the annual years and give no fallback
            fallback = self._remove_clouds(ds).reindex(year=output.year)
            missings = output.isnull() | (output["count"] <= 4)
            output = output.where(~missings, fallback)
        return output

    def _remove_clouds(self, ds):
        """Set pixels the model classes as cloud to NaN."""
        mask = self.calculate_mask(ds)
        return ds.where(mask.Predictions != self.code_for_name("cloud"))
