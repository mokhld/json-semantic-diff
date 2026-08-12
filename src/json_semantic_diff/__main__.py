"""Enable ``python -m json_semantic_diff`` as an alias for the console script."""

import sys

from json_semantic_diff._cli import main

if __name__ == "__main__":
    sys.exit(main())
