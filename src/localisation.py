import argparse
import logging
from pathlib import Path

import Utils.file_helper as fh
import Utils.general_helper as gh
from measurement import get_live_measurement, process_evaluation_data
from Models import models
from Processing.filtering import KalmanFilter
from Utils.constants import Prior

logging.basicConfig(filename='logs/localisation.log', level=logging.ERROR)

logger = logging.getLogger(__name__)


def _filter_measurement(measurement, position_filter_map, position, filtering, filter_class):
    key = gh.hash_2D_coordinate(*position)
    filter_map = position_filter_map.setdefault(key, {})
    for beacon, rssi_value in measurement.items():
        if beacon not in filter_map:
            filter_map[beacon] = filter_class()
        if filtering:
            measurement[beacon] = filter_map[beacon].predict_and_update(rssi_value)
    return filter_map


def run_localisation_on_file(evaluation_data_filepath,model,filtering=True,filter = KalmanFilter):


    evaluation_data = fh.load_evaluation_data(evaluation_data_filepath)
    evaluation_data = process_evaluation_data(evaluation_data)

    position_filter_map = {}

    position_predictions = []
    for position,measurement in evaluation_data:
            _filter_measurement(
                measurement, position_filter_map, position, filtering, filter
            )
            predicted_position = model.predict_position(measurement)
            position_predictions.append((position,predicted_position))

    return position_predictions


def run_convergence_localisation_on_file(evaluation_data_filepath,model,filtering=True,filter=KalmanFilter):
        evaluation_data = fh.load_evaluation_data(evaluation_data_filepath)
        evaluation_data = process_evaluation_data(evaluation_data)

        position_filter_map = {}
        reset_map = False
        position_predictions = []
        for position,measurement in evaluation_data:
                h = gh.hash_2D_coordinate(*position)
                is_new_position = h not in position_filter_map
                if is_new_position:
                    reset_map = True
                _filter_measurement(
                    measurement, position_filter_map, position, filtering, filter
                )
                predicted_position = model.predict_convergent_position(measurement,reset_map)
                reset_map = False
                position_predictions.append((position,predicted_position))

        return position_predictions


def live_localisation(training_filepath:Path):
    """Used for live localisation: Spits out position predictions continuously

    Args:
        training_filepath (Path): The training data for the model.
    """

    #standard gaussian is used for the model without a prior
    model = models.GaussianProcessModel(training_filepath, prior=Prior.UNIFORM, cell_size=1, filter=True)


    previous_measurement = None
    while True:
        previous_measurement = get_live_measurement(previous_measurement)
        stripped_measurement = {
            beacon: reading[0]
            for beacon, reading in previous_measurement.items()
        }

        position_prediction = model.predict_position(stripped_measurement)
        print(f"Position Prediction: {position_prediction}")
        logger.debug(position_prediction)

def adhoc_localisation(training_filepath):
    """NOT DONE : load training data, translate training data based on predicted position, add to map"""
    return


def main():
    print("Welcome to the localisation file")

    parser = argparse.ArgumentParser()
    parser.add_argument("mode", help="Plotting Wanted")
    parser.add_argument(
        "file", help="The file with the training data in it.")
    args = parser.parse_args()

    modes = ["live", "adhoc",]
    if args.mode not in modes:
        print("Mode should be in " + ",".join(modes))
    else:
        training_data = Path(args.file)

        if args.mode == "live":
            live_localisation(training_data)
        if args.mode == "adhoc":
            adhoc_localisation(training_data)



if __name__ == "__main__":
    main()