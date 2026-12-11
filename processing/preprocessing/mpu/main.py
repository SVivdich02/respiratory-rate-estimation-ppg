import regular_time_grid as rg
import pandas as pd


def main():
    mpu_main()


def mpu_main():
    step = rg.RegularTimeGrid()
    df = pd.read_csv("mpu_20261207.csv")
    df_output = step.run(df)
    df_output.to_parquet("mpu_20261207.parquet", index=False)


def max_main():
    config = rg.RegularTimeGridConfig(["red", "ir"], "max_t_ms", 10, 50, True, "ir", 0)
    step = rg.RegularTimeGrid(config)
    df = pd.read_csv("max_20261207.csv")
    step.run(df)


if __name__ == "__main__":
    main()
