# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
# Copyright 2026 Aitherium
CC      ?= cc
CFLAGS  ?= -O2 -Wall -Wextra
CFLAGS  += -std=c11 -D_GNU_SOURCE
LDLIBS  += -lm

all: demo_swarm test_l3pin

demo_swarm: demo_swarm.c l3pin.c l3pin.h
	$(CC) $(CFLAGS) -o $@ demo_swarm.c l3pin.c $(LDLIBS)

test_l3pin: test_l3pin.c l3pin.c l3pin.h
	$(CC) $(CFLAGS) -o $@ test_l3pin.c l3pin.c $(LDLIBS)

test: test_l3pin
	./test_l3pin

demo: demo_swarm
	./demo_swarm

clean:
	rm -f demo_swarm test_l3pin

.PHONY: all test demo clean
