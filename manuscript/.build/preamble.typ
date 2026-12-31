// Figures and tables must be able to split across a page boundary: a block taller than the space
// left on the page is overprinted, not moved, which is what once cut off the end of Table 4 and of
// the long figure captions. Pandoc emits a table.header row, so Typst repeats the column headings
// on the continuation page. Making tables unbreakable instead was tried and reinstated the Table 4
// overprint, because that table is taller than one page.
#show figure: set block(breakable: true)
#set table(inset: 5pt)
// Ragged-right inside table cells: justification in a narrow column opens large gaps.
#show table: set par(justify: false)
#show figure.caption: set text(size: 0.9em)
#show figure.caption: set par(justify: true, leading: 0.55em)
// Inline code such as `rank_genes_groups_cov_all[:20]` is one unbreakable atom and overflowed its
// table column, printing on top of the neighbouring cell. Insert zero-width break opportunities so
// it can wrap. The glyphs themselves are unchanged.
#show raw.where(block: false): it => {
  show "_": "_" + sym.zws
  show "[": sym.zws + "["
  show ".": "." + sym.zws
  show "/": "/" + sym.zws
  it
}
