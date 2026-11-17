def add_wind_sincos(df, wind_col="DWD"):
    wind_dir_map = {
        "N": 0, "NNE": 22.5, "NE": 45, "ENE": 67.5,
        "E": 90, "ESE": 112.5, "SE": 135, "SSE": 157.5,
        "S": 180, "SSW": 202.5, "SW": 225, "WSW": 247.5,
        "W": 270, "WNW": 292.5, "NW": 315, "NNW": 337.5
    }
    if wind_col in df.columns:
        df = df.copy()
        df["DWD_deg"] = df[wind_col].map(wind_dir_map)
        theta = np.deg2rad(df["DWD_deg"])
        df["DWD_sin"] = np.sin(theta)
        df["DWD_cos"] = np.cos(theta)
        df = df.drop(columns=[wind_col, "DWD_deg"])
    return df


def get_default_scalers():
    return {
        "temp": PowerTransformer(method="yeo-johnson"),
        "rh": QuantileTransformer(output_distribution="uniform", random_state=42),
        "prs": QuantileTransformer(output_distribution="normal", random_state=42),
        "rain": ("log1p", MinMaxScaler()),
        "wind": RobustScaler()
    }

