CC      ?= gcc
CFLAGS  ?= -std=c11 -O3 -march=native -ffast-math -Wall -Wextra -fopenmp
LDLIBS  = -lGL -lX11 -lm
TARGET  = build/gravity-sim

all: $(TARGET)

$(TARGET): src/main.c
	@mkdir -p build
	$(CC) $(CFLAGS) -o $@ $< $(LDLIBS)

debug: CFLAGS = -std=c11 -g -O0 -Wall -Wextra
debug: clean $(TARGET)

run: $(TARGET)
	./$(TARGET)

clean:
	rm -rf build

.PHONY: all debug run clean
