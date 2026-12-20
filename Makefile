CFLAGS = -Wall -Wshadow -O3 -g -march=native -MMD -Wextra -Wformat -Wunused-parameter -Wdouble-promotion -DGENANN_USE_FLOAT
LDLIBS = -lm

all: test example1 example2 example3 example4

test: test.o genann.o

check: test
	./$^

example1: example1.o genann.o

example2: example2.o genann.o

example3: example3.o genann.o

example4: example4.o genann.o

clean:
	$(RM) *.o *.d
	$(RM) test example1 example2 example3 example4 *.exe
	$(RM) persist.txt

.PHONY: clean

-include $(wildcard *.d)
