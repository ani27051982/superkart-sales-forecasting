#!/bin/sh
case "$1" in
  *Username*) echo "$GITHUB_USERNAME" ;;
  *) echo "$GITHUB_TOKEN" ;;
esac
