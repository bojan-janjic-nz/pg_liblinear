MODULE_big = pg_liblinear
OBJS = src/pg_liblinear.o

EXTENSION = pg_liblinear
DATA = pg_liblinear--1.0.sql pg_liblinear--1.0--1.1.sql pg_liblinear--1.1.sql
REGRESS = train

PG_CFLAGS = -std=c99 -O2 -Wall -Wextra
SHLIB_LINK = -llinear -Wl,--no-as-needed -lstdc++ -Wl,--as-needed -lm

PG_CONFIG = pg_config
PGXS := $(shell $(PG_CONFIG) --pgxs)
include $(PGXS)