import pymupdf
doc= pymupdf.open("11_2025_GE_WITH_GS_GRP_II_IIA.pdf")

cnt=0

for i in range(len(doc)):
    page = doc[i]
    text=page.get_text("text").strip()
    cnt += len(text)==0
    print("page text count : ", len(text))
    # print(page.get_images(full=True))


print("Zero text page count :",cnt)