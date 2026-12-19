

export PYTHONPATH=.

# todo move mask creation to dataset imputer

# the purpose of the create dataset should just be to pull all the data from the streams into a dataset


#python3 belle_bot/vision/dataset/create_dataset.py \
#  --path "/run/media/belle/Houston/datasets/vision-encoder/v1/temp-%06d.tar" \
#  --subset "train"


#python3 belle_bot/vision/encoder/dataset/create_dataset.py \
#  --path "/run/media/belle/Houston/datasets/vision-encoder/v1/test-%06d.tar" \
#  --config.subset "test"


# run the imputer
PYTHONPATH=. python3 belle_bot/vision/dataset/create_dataset.py \
  --input_path "..." \
  --output_path "..."

# delete the temp dir

# run funciton to create the dataset again but this time add in maps and downsample from frequency
# todo in future put the masks in when doing the next step or preprocessing, where we insert all other data
PYTHONPATH=. python3 belle_bot/vision/dataset/create_dataset.py \
  --subset "train" \
  --path "vision-train-%06d.tar" \
  --path "/run/media/belle/Houston/datasets/vision-encoder/v1/train-%06d.tar" \
  --frequency_map "frequency_map"
