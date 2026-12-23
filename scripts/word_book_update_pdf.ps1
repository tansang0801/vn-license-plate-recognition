# Cuốn hoàn chỉnh: mở .docx bằng Word (COM, ẩn), cập nhật mọi trường (SEQ, PAGE), mục lục và danh mục hình/bảng
# hai lượt (lượt 2 để số trang đúng sau khi mục lục dài ra), lưu lại .docx, xuất PDF, in số trang.
# Dùng: powershell -NoProfile -ExecutionPolicy Bypass -File scripts\word_book_update_pdf.ps1 <file.docx>
param([Parameter(Mandatory = $true)][string]$Docx)
$src = (Resolve-Path $Docx).Path
$pdf = [IO.Path]::ChangeExtension($src, '.pdf')
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
try {
    $d = $w.Documents.Open($src, $false, $false)
    for ($i = 0; $i -lt 2; $i++) {
        $null = $d.Fields.Update()
        foreach ($t in $d.TablesOfContents) { $null = $t.Update() }
        foreach ($t in $d.TablesOfFigures) { $null = $t.Update() }
        $d.Repaginate()
    }
    foreach ($t in $d.TablesOfContents) { $null = $t.UpdatePageNumbers() }
    foreach ($t in $d.TablesOfFigures) { $null = $t.UpdatePageNumbers() }
    $d.Save()
    $pages = $d.ComputeStatistics(2)
    $d.SaveAs2($pdf, 17)
    $d.Close($false)
    "pages=$pages"
    "toc=$($d.TablesOfContents.Count)"
    "pdf=$pdf"
} finally { $w.Quit() }
