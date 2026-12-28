SRC_DIR := posts
MARKDOWN_FILES := $(wildcard $(SRC_DIR)/*.md)
HTML_FILES := $(MARKDOWN_FILES:.md=.html) index.html

PANDOC_COMMON := pandoc -s --template=template.html --highlight-style=pygments

all: $(HTML_FILES)

$(SRC_DIR)/%.html: $(SRC_DIR)/%.md template.html
	$(PANDOC_COMMON) --mathjax -V is_post=true -c ../style.css $< -o $@

index.html: index.md template.html
	$(PANDOC_COMMON) -c style.css $< -o $@

clean:
	rm -f $(HTML_FILES)

serve: all
	@echo "Starting Python HTTP server on http://localhost:8000"
	@python3 -m http.server 8000

.PHONY: all clean serve
