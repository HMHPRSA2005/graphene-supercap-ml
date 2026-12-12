import sys

from app.cua_so import main, tu_kiem

if __name__ == "__main__":
    if "--tu-kiem" in sys.argv:
        raise SystemExit(tu_kiem())
    main()
