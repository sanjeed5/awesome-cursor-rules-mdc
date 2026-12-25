---
name: django
description: Build and review Django apps, including the ORM, migrations, async views, background tasks and Django REST Framework. Use when writing models, querysets, views, serializers or migrations, fixing N+1 queries, or upgrading to Django 6.
license: MIT
metadata:
  targets: "Django 6.1 and Django REST Framework 3.18, with 5.2 LTS differences noted"
  reviewed: "2026-12-23"
---

# Django

Check the version first with `python -m django --version`. Django 5.2 LTS is still common and lacks the 6.x features marked below.

## Models

- Set a custom user model before the first migration. Changing it later is very hard. Refer to it as `settings.AUTH_USER_MODEL` in models and `get_user_model()` elsewhere.
- Put rules that must always hold in database constraints. Form and serializer validation is skipped by `bulk_create()`, `update()` and scripts.
- `save()` doesn't call `full_clean()`, so model validators don't run unless a form or your code calls it.
- Use `TextChoices` for fixed options, and give every `ForeignKey` a clear `related_name`.
- Don't add `null=True` to text fields without a reason. It gives you two kinds of empty.

```python
# shop/models.py
from django.conf import settings
from django.db import models
from django.db.models import F, Q


class Product(models.Model):
    name = models.CharField(max_length=200)
    stock = models.PositiveIntegerField(default=0)

    def __str__(self) -> str:
        return self.name


class Order(models.Model):
    class Status(models.TextChoices):
        OPEN = "open"
        PAID = "paid"

    customer = models.ForeignKey(
        settings.AUTH_USER_MODEL, on_delete=models.PROTECT, related_name="orders"
    )
    product = models.ForeignKey(
        Product, on_delete=models.PROTECT, related_name="orders"
    )
    quantity = models.PositiveIntegerField()
    status = models.CharField(
        max_length=10, choices=Status.choices, default=Status.OPEN
    )
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.CheckConstraint(
                condition=Q(quantity__gt=0), name="order_quantity_positive"
            ),
        ]
        indexes = [models.Index(fields=["customer", "-created_at"])]

    def __str__(self) -> str:
        return f"Order {self.pk}"


class OutOfStock(Exception):
    pass


def reserve(product_id: int, quantity: int) -> None:
    """Take stock in one query, so two requests can't both take the last item."""
    updated = Product.objects.filter(pk=product_id, stock__gte=quantity).update(
        stock=F("stock") - quantity
    )
    if not updated:
        raise OutOfStock
```

## Queries

- Load related objects up front: `select_related()` for foreign keys, `prefetch_related()` for many-to-many and reverse relations.
- On 6.1+, `queryset.fetch_mode(models.FETCH_PEERS)` loads a missing relation for the whole result set in one go. Use `FETCH_RAISE` on hot paths to make an unexpected query fail.
- Calling `.filter()` on a prefetched relation runs a new query. Use `Prefetch(..., queryset=...)` instead.
- Use `F()` for counters. Reading a value, changing it in Python and saving it loses updates when two requests overlap.
- Combining two `Count()` calls across different relations multiplies the results. Add `distinct=True` or use subqueries.
- `update()`, `bulk_create()` and `bulk_update()` skip `save()` and its signals.
- Use `.exists()` to test for rows and `.count()` to count them, unless you're loading them anyway.

## Transactions and background work

- Wrap related writes in `transaction.atomic()`. Don't catch database errors inside the block. Catch them outside it.
- `select_for_update()` only works inside `atomic()`.
- Start background work with `transaction.on_commit()`, or a worker may look for a row that isn't saved yet. Pass IDs, not model instances.
- Django 6.0+ has `django.tasks`, but it only defines and queues tasks. The built-in backends are for development and testing. In production, you need a backend and a worker from another package.

```python
# shop/services.py
from functools import partial

from django.db import transaction
from django.tasks import task

from shop.models import Order, reserve


@task
def send_receipt(order_id: int) -> str:
    order = Order.objects.select_related("customer").get(pk=order_id)
    return f"receipt for {order.customer.get_username()}"


def place_order(*, customer_id: int, product_id: int, quantity: int) -> Order:
    with transaction.atomic():
        reserve(product_id, quantity)
        order = Order.objects.create(
            customer_id=customer_id, product_id=product_id, quantity=quantity
        )
        transaction.on_commit(partial(send_receipt.enqueue, order_id=order.pk))
    return order
```

## Django REST Framework

- Limit `get_queryset()` to what the user may see. `has_object_permission()` isn't checked on list views.
- Set the default permission class to `IsAuthenticated` in settings. DRF's own default is `AllowAny`.
- List serializer fields by name. `fields = "__all__"` exposes every field you add later.
- Fields the server sets, such as owner or status, must be read-only.
- Load everything the serializer reads in `get_queryset()`. Nested serializers are the usual cause of N+1 queries.
- Always paginate list endpoints.

```python
# shop/api.py
from django.db.models import QuerySet
from rest_framework import mixins, permissions, serializers, viewsets
from rest_framework.exceptions import ValidationError

from shop.models import Order, OutOfStock
from shop.services import place_order


class OrderSerializer(serializers.ModelSerializer):
    product_name = serializers.CharField(source="product.name", read_only=True)

    class Meta:
        model = Order
        fields = ["id", "product", "product_name", "quantity", "status", "created_at"]
        read_only_fields = ["status", "created_at"]
        extra_kwargs = {"quantity": {"min_value": 1}}


class OrderViewSet(
    mixins.CreateModelMixin,
    mixins.ListModelMixin,
    mixins.RetrieveModelMixin,
    viewsets.GenericViewSet,
):
    serializer_class = OrderSerializer
    permission_classes = [permissions.IsAuthenticated]

    def get_queryset(self) -> QuerySet[Order]:
        return (
            Order.objects.filter(customer=self.request.user)
            .select_related("product")
            .order_by("-created_at", "-pk")
        )

    def perform_create(self, serializer: OrderSerializer) -> None:
        data = serializer.validated_data
        try:
            serializer.instance = place_order(
                customer_id=self.request.user.pk,
                product_id=data["product"].pk,
                quantity=data["quantity"],
            )
        except OutOfStock as err:
            raise ValidationError({"quantity": "Not enough stock."}) from err
```

## Testing

Test query counts as well as results, with more than one row. Use `captureOnCommitCallbacks(execute=True)` to run `on_commit` hooks in a `TestCase`.

```python
# shop/tests.py
from django.contrib.auth import get_user_model
from django.test import TestCase
from rest_framework.test import APIClient

from shop.models import Order, Product


class OrderApiTests(TestCase):
    @classmethod
    def setUpTestData(cls) -> None:
        users = get_user_model().objects
        cls.ada = users.create_user("ada")
        cls.bob = users.create_user("bob")
        cls.product = Product.objects.create(name="Lamp", stock=5)

    def setUp(self) -> None:
        self.api = APIClient()
        self.api.force_authenticate(self.ada)

    def test_create_takes_stock(self) -> None:
        with self.captureOnCommitCallbacks(execute=True) as callbacks:
            response = self.api.post(
                "/orders/", {"product": self.product.pk, "quantity": 2}
            )
        self.assertEqual(response.status_code, 201)
        self.assertEqual(len(callbacks), 1)
        self.product.refresh_from_db()
        self.assertEqual(self.product.stock, 3)

    def test_rejects_more_than_stock(self) -> None:
        response = self.api.post(
            "/orders/", {"product": self.product.pk, "quantity": 6}
        )
        self.assertEqual(response.status_code, 400)
        self.assertFalse(Order.objects.exists())

    def test_list_hides_other_users_and_uses_fixed_queries(self) -> None:
        for customer in (self.ada, self.ada, self.ada, self.bob):
            Order.objects.create(customer=customer, product=self.product, quantity=1)
        with self.assertNumQueries(2):  # count for pagination, then the page
            response = self.api.get("/orders/")
        self.assertEqual(response.data["count"], 3)
```

## Migrations

- Never edit a migration that has run in production. Add a new one.
- Split risky changes into steps: add the column as nullable, deploy, fill it in batches, then make it required.
- In `RunPython`, get models with `apps.get_model()`, and provide a reverse function.
- On PostgreSQL, build indexes on large tables with `AddIndexConcurrently` in a migration that has `atomic = False`.

## Async

- Use async views for slow network calls. Most ordinary database views gain nothing.
- Use the `a` methods, such as `aget()` and `acreate()`, and `async for` on querysets.
- `transaction.atomic()` doesn't work in async code. Put the block in a normal function and call it with `sync_to_async()`.

## Upgrading to 6.x

- Django 6.0 and later need Python 3.12.
- `CheckConstraint(check=...)` is gone. Use `condition=`.
- `DEFAULT_AUTO_FIELD` now defaults to `BigAutoField`. If an older project never set it, set `AutoField` explicitly to avoid unexpected migrations.
- 6.1 deprecates `EMAIL_BACKEND` and the other `EMAIL_*` connection settings in favour of `MAILERS`.
- 6.1 adds `DB_CASCADE` and similar options for `on_delete`. They're faster, but `pre_delete` and `post_delete` signals don't run.
- 6.1 drops PostgreSQL 14, MySQL below 8.4 and MariaDB below 10.11.

## Check your work

```bash
python manage.py makemigrations --check --dry-run
python -W error::DeprecationWarning manage.py test
python manage.py check --deploy   # with production settings
```
