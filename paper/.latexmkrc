# latexmk configuration. latexmk auto-detects biber vs bibtex from the build.
$pdf_mode = 1;
$pdflatex = 'pdflatex -synctex=1 -interaction=nonstopmode -file-line-error %O %S';
$bibtex_use = 2;            # run bibtex/biber and rerun as needed
$max_repeat = 5;
@default_files = ('main.tex');
$clean_ext = 'bbl run.xml synctex.gz nav snm vrb';
