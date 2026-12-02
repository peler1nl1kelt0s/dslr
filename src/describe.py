import sys
from utils import load_csv

def main():
   if len(sys.argv) == 2:
        data_path = sys.argv[1]
        data =load_csv(path=data_path)
   else:
        pass


if __name__ == "__main__":
    main()

