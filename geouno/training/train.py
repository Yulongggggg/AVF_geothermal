"""Train the fixed-POD GeoUNO model with the shared 198-epoch comparison protocol."""

from ..baselines.train import main as train_comparison


def main(argv=None):
    return train_comparison(argv, geouno_only=True)


if __name__ == "__main__":
    main()
